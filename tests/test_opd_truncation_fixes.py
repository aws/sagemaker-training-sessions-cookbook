"""The OPD truncation / term-balance controls.

Long-context on-policy distillation can collapse response length: a truncated
response is still scored by the teacher, so the student learns to stop early.
This module covers the controls that prevent it -- the sampler's truncation flag
on transitions (``rl.rollouts.sample_finish`` and ``rollout/frac_truncated``),
``--distill_skip_truncated``, ``--distill_adv_norm rms``,
``--distill_answer_only`` on the OPD path (including gpt-oss's final channel),
and the length-bias diagnostics at ``</think>`` / the stop token.

The env-side half of the same story (``--truncation_reward`` on the IFEval env)
lives in ``tests/test_ifeval.py``. Nothing here contacts the service or the Hub.
"""

import asyncio
import json
import math
from types import SimpleNamespace

import pytest

from tests.test_distill import _CharTokenizer, _FakeClient, _template, _transition
from training_sessions_cookbook.distill import context as dctx
from training_sessions_cookbook.distill import losses
from training_sessions_cookbook.distill import teacher as dteacher
from training_sessions_cookbook.distill import train as dtrain
from training_sessions_cookbook.distill.advantages import DistillAdvantageFn, reasoning_unclosed
from training_sessions_cookbook.rl import envs
from training_sessions_cookbook.rl import train as rl
from training_sessions_cookbook.rl.envs import ifeval
from training_sessions_cookbook.rl.metrics import compute_token_turn_stats
from training_sessions_cookbook.rl.rollouts import rollout_one, sample_finish
from training_sessions_cookbook.rl.runstate import set_shared_dataset

_TOK = _CharTokenizer()


def _fn(value=-0.2, client=None, **kw):
    kw.setdefault("logprob_check_samples", 0)
    return DistillAdvantageFn(
        teacher=dteacher.Teacher(client or _FakeClient(value=value), name="t"),
        context=dctx.SameContext(tokenizer=_TOK, template_fn=_template), **kw)


def _ep(obs, act, *, reward, truncated=None, stop_reason=None, logprob=-0.5):
    info = {"step_info": {}}
    if truncated is not None:
        info.update(truncated=truncated, stop_reason=stop_reason or ("length" if truncated else "stop"))
    return [_transition(obs, act, reward=reward, logprob=logprob, info=info)]


def _rms(values):
    return math.sqrt(sum(a * a for a in values) / len(values))


# --- truncation flag on transitions --------------------------------------------------


def test_sample_finish_reads_stop_reason_then_falls_back_to_length():
    seq = lambda n, reason=None: SimpleNamespace(tokens=[1] * n, stop_reason=reason)
    assert sample_finish(seq(3, "length"), 64) == ("length", True)
    assert sample_finish(seq(64, "stop"), 64) == ("stop", False)  # ended on a stop token
    assert sample_finish(seq(3, SimpleNamespace(value="LENGTH")), 64) == ("length", True)
    assert sample_finish(seq(3, "StopReason.MAX_TOKENS"), 64)[1] is True
    no_reason = SimpleNamespace(tokens=[1] * 64)
    assert sample_finish(no_reason, 64) == (None, True)
    assert sample_finish(SimpleNamespace(tokens=[1] * 63), 64) == (None, False)
    assert sample_finish(no_reason, None) == (None, False)


class _OneShotBackend:
    def __init__(self, text, stop_reason):
        self.text, self.stop_reason = text, stop_reason

    def wrap_prompt(self, tokens):
        return list(tokens)

    async def sample_async(self, client, prompt, *, num_samples, sampling_params):
        toks = _TOK.encode(self.text)
        seq = SimpleNamespace(tokens=toks, logprobs=[-0.1] * len(toks), stop_reason=self.stop_reason)
        return SimpleNamespace(sequences=[seq])


def _ifeval_rollout(text, stop_reason, truncation_reward):
    """One rollout against the IFEval env: 'answer in double quotation marks'."""
    env = ifeval.IFEvalEnv(truncation_reward=truncation_reward)
    row = ifeval.normalize_row({"prompt": "Answer in quotes.",
                                "instruction_id_list": ["startend:quotation"], "kwargs": [{}]})
    return asyncio.run(rollout_one(
        row, env, lambda obs: obs, None, SimpleNamespace(max_tokens=4096), 1, _TOK,
        _OneShotBackend(text, stop_reason)))[0]


def test_rollout_records_truncation_and_the_penalty_applies_only_to_truncated():
    # A truncated response is penalised whatever its grade (here: a passing response cut short).
    cut = _ifeval_rollout('"quoted"', "length", -0.1)
    assert (cut.info["truncated"], cut.info["stop_reason"]) == (True, "length")
    assert cut.reward == -0.1
    assert cut.info["step_info"]["truncated"] is True
    assert cut.info["step_info"]["graded_reward"] == 1.0  # it would have scored 1.0
    done = _ifeval_rollout('"quoted"', "stop", -0.1)
    assert (done.info["truncated"], done.reward) == (False, 1.0)
    assert done.info["step_info"]["truncated"] is False
    assert _ifeval_rollout("unquoted", "stop", -0.1).reward == 0.0
    # Off (the default): a truncated response is graded like any other.
    assert _ifeval_rollout("unquoted", "length", None).reward == 0.0
    assert _ifeval_rollout('"quoted"', "length", None).reward == 1.0


def _ifeval_factory(extra=()):
    """Resolve --env_type ifeval through the registry on in-memory rows (no Hub access)."""
    args = rl.parse_with_config(rl.build_parser(envs=("ifeval",)),
                                ["--base_model", "Qwen/Qwen3.6-27B", "--env_type", "ifeval",
                                 "--ifeval_val", "none"] + list(extra))
    set_shared_dataset(args, [ifeval.normalize_row(
        {"prompt": "Q", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]})])
    return args, envs.get_env_factory("ifeval", args)


def test_truncation_reward_flag_reaches_the_env_factory():
    args, factory = _ifeval_factory()
    assert args.truncation_reward is None and factory().truncation_reward is None
    _, factory = _ifeval_factory(["--truncation_reward", "-0.1"])
    assert factory().truncation_reward == -0.1


def test_frac_truncated_rollout_metric():
    eps = [_ep("Q", "ab", reward=0, truncated=True), _ep("Q", "cd", reward=0, truncated=False),
           [_transition("Q", "ef")]]  # built outside a rollout: no info
    flat = [t for ep in eps for t in ep]
    assert compute_token_turn_stats(eps, flat)["frac_truncated"] == pytest.approx(1 / 3)
    assert compute_token_turn_stats([], [])["frac_truncated"] == 0.0


# --- --distill_skip_truncated ---------------------------------------------------------


def test_skip_truncated_zeroes_distillation_keeps_task_and_skips_the_teacher():
    client = _FakeClient(value=-0.2)
    fn = _fn(client=client, skip_truncated=True, task_lambda=0.5)
    group = [_ep("Q", "cut off", reward=0.0, truncated=True),
             _ep("Q", "done", reward=1.0, truncated=False)]
    flat = asyncio.run(fn([group], step=0))
    # rewards [0, 1] -> GRPO [-1, +1]; distillation = -0.2 - (-0.5) = 0.3.
    assert flat[0].advantage == pytest.approx([0.5 * -1.0] * len("cut off"), abs=1e-6)
    assert flat[1].advantage == pytest.approx([0.5 * 0.3 + 0.5] * len("done"), abs=1e-6)
    assert len(client.prompts) == 1  # the truncated response was never scored
    m = fn.pop_step_metrics()
    assert m["distill/frac_truncated_skipped"] == 0.5
    assert (m["distill/num_truncated_skipped"], m["distill/num_unclosed_reasoning_skipped"]) == (1, 0)
    assert m["distill/frac_sequences_scored"] == 1.0  # skipped is not "unscored"
    assert fn.pop_step_metrics()["distill/num_truncated_skipped"] == 0


def test_skip_truncated_off_by_default_distils_truncated_responses():
    fn = _fn()
    group = [_ep("Q", "cut off", reward=0.0, truncated=True)]
    flat = asyncio.run(fn([group], step=0))
    assert flat[0].advantage == pytest.approx([0.3] * len("cut off"))
    assert "distill/frac_truncated_skipped" not in fn.pop_step_metrics()


def test_skip_truncated_catches_an_unclosed_reasoning_block():
    open_m, close_m = _TOK.encode("[T]"), _TOK.encode("[/T]")
    assert reasoning_unclosed(_TOK.encode("Q[T]still"), open_m, close_m)
    assert not reasoning_unclosed(_TOK.encode("Q[T]x[/T]ans"), open_m, close_m)
    assert not reasoning_unclosed(_TOK.encode("Q no reasoning"), open_m, close_m)
    assert reasoning_unclosed(_TOK.encode("[T]a[/T]b[T]c"), open_m, close_m)  # last block open
    fn = _fn(skip_truncated=True, reasoning_markers=(open_m, close_m), alpha_task=1.0)
    group = [_ep("Q[T]", "thinking", reward=0.0, truncated=False),   # stopped, never closed
             _ep("Q[T]", "x[/T]ans", reward=1.0, truncated=False)]
    flat = asyncio.run(fn([group], step=0))
    assert flat[0].advantage == pytest.approx([-1.0] * len("thinking"), abs=1e-6)
    assert flat[1].advantage == pytest.approx([1.3] * len("x[/T]ans"), abs=1e-6)
    m = fn.pop_step_metrics()
    assert (m["distill/num_truncated_skipped"], m["distill/num_unclosed_reasoning_skipped"]) == (0, 1)


def test_reasoning_marker_tokens_resolve_by_format():
    class _Special(_CharTokenizer):
        ids = {"<think>": [151667], "</think>": [151668], "<|end|>": [200007],
               "<|channel|>analysis<|message|>": [200005, 35644, 200008],
               "<|channel|>final<|message|>": [200005, 17196, 200008]}

        def encode(self, text, add_special_tokens=False):
            return self.ids.get(text) or super().encode(text)

    on = lambda **kw: SimpleNamespace(distill_skip_truncated=True, **kw)
    assert dtrain.reasoning_marker_tokens(on(template="hf", base_model="Qwen/Qwen3.5-9B"),
                                          _Special()) == ([151667], [151668])
    assert dtrain.reasoning_marker_tokens(on(template="gpt_oss"), _Special()) == (
        [200005, 35644, 200008], [200007])
    assert dtrain.reasoning_marker_tokens(
        SimpleNamespace(distill_skip_truncated=False, template="hf"), _Special()) is None
    # No special tokens (a non-thinking family): the stop reason alone decides.
    assert dtrain.reasoning_marker_tokens(on(template="hf", base_model="m"), _CharTokenizer()) is None


# --- --distill_adv_norm rms -----------------------------------------------------------


def test_distill_rms_scale_formula_and_edge_cases():
    rms, scale = losses.distill_rms_scale([[3.0, 0.0], [4.0]], num_active=2)
    assert rms == pytest.approx(math.sqrt((9 + 16) / 2)) and scale == pytest.approx(1 / rms)
    assert losses.distill_rms_scale([[0.0]], 0) == (0.0, 1.0)
    assert losses.distill_rms_scale([[1e-12]], 1)[1] == 1.0  # no blow-up of a ~0 signal


def _varying_client():
    """Teacher log-prob depends on the token: 'a' -> -0.1, 'b' -> -2.5, others -> -0.5."""
    lp = {ord("a"): -0.1, ord("b"): -2.5}
    return _FakeClient(fn=lambda prompt: [None] + [lp.get(t, -0.5) for t in prompt[1:]])


def test_rms_norm_makes_the_distillation_term_unit_scale_like_the_task_term():
    def group():
        return [_ep("Q", "aab", reward=0.0, logprob=-0.5), _ep("Q", "bbb", reward=1.0, logprob=-0.5)]

    off = _fn(client=_varying_client(), task_lambda=0.5)
    raw_flat = asyncio.run(off([group()], step=0))
    raw = [(a - 0.5 * s) / 0.5 for t, s in zip(raw_flat, (-1.0, 1.0)) for a in t.advantage]
    m_off = off.pop_step_metrics()
    assert m_off["distill/adv_rms"] == pytest.approx(_rms(raw))
    assert m_off["task/adv_rms"] == pytest.approx(1.0)  # GRPO: unit scale by construction
    assert "distill/adv_norm_scale" not in m_off
    assert _rms(raw) > 1.5  # unnormalized: the distillation term dominates

    on = _fn(client=_varying_client(), task_lambda=0.5, adv_norm="rms")
    flat = asyncio.run(on([group()], step=0))
    normed = [(a - 0.5 * s) / 0.5 for t, s in zip(flat, (-1.0, 1.0)) for a in t.advantage]
    assert _rms(normed) == pytest.approx(1.0)
    assert normed == pytest.approx([r / _rms(raw) for r in raw])  # same signs and ratios
    m = on.pop_step_metrics()
    assert m["distill/adv_rms"] == pytest.approx(_rms(raw))  # logged before the norm
    assert m["distill/adv_rms_normalized"] == pytest.approx(1.0)
    assert m["distill/adv_norm_scale"] == pytest.approx(1 / _rms(raw))
    assert m["task/adv_rms"] == pytest.approx(1.0)


def test_rms_norm_off_is_a_no_op():
    def run(**kw):
        fn = _fn(client=_varying_client(), alpha_task=0.3, **kw)
        return [t.advantage for t in asyncio.run(fn([[_ep("Q", "ab", reward=0.0),
                                                     _ep("Q", "ba", reward=1.0)]], step=0))]

    assert run() == run(adv_norm="none")
    with pytest.raises(ValueError):
        _fn(adv_norm="std")


def test_rms_norm_is_per_group_so_streaming_does_not_change_it():
    def groups():
        return [[_ep("Q", "aaa", reward=0.0), _ep("Q", "bbb", reward=1.0)],
                [_ep("Q", "ccc", reward=1.0), _ep("Q", "cab", reward=1.0)]]  # no task signal

    batched = _fn(client=_varying_client(), task_lambda=0.5, adv_norm="rms")
    together = [t.advantage for t in asyncio.run(batched(groups(), step=0))]
    streamed = _fn(client=_varying_client(), task_lambda=0.5, adv_norm="rms")
    apart = [t.advantage for g in groups() for t in asyncio.run(streamed([g], step=0))]
    assert [a for adv in together for a in adv] == pytest.approx([a for adv in apart for a in adv])
    # The zero-task-variance group still gets a unit-scale distillation signal.
    assert _rms([a / 0.5 for adv in together[2:] for a in adv]) == pytest.approx(1.0)


def test_rms_norm_with_answer_only_uses_the_answer_tokens():
    marker = _TOK.encode("|F|")
    fn = _fn(client=_varying_client(), task_lambda=0.5, adv_norm="rms", answer_marker=marker)
    flat = asyncio.run(fn([[_ep("Q", "bb|F|ab", reward=0.0), _ep("Q", "aa|F|bb", reward=1.0)]],
                          step=0))
    n = len("bb|F|")
    for t, task in zip(flat, (-1.0, 1.0)):
        assert t.advantage[:n] == pytest.approx([0.5 * task] * n, abs=1e-6)  # reasoning: task only
    answer = [(a - 0.5 * task) / 0.5 for t, task in zip(flat, (-1.0, 1.0)) for a in t.advantage[n:]]
    assert _rms(answer) == pytest.approx(1.0)
    assert fn.pop_step_metrics()["distill/frac_active_tokens"] == pytest.approx(4 / 14)


# --- --distill_answer_only on the OPD path --------------------------------------------


class _MarkerTokenizer(_CharTokenizer):
    """Char tokenizer with the chat markers as single special tokens."""

    SPECIAL = {"<think>": 1001, "</think>": 1002, "<|end|>": 1003,
               "<|channel|>analysis<|message|>": 1004, "<|channel|>final<|message|>": 1005}

    def encode(self, text, add_special_tokens=False):
        if text in self.SPECIAL:
            return [self.SPECIAL[text]]
        return super().encode(text)


async def _make_fn(argv, method, monkeypatch, envs_=("ifeval",)):
    async def fake_teacher(args, backend, tokenizer):
        return dteacher.Teacher(_FakeClient(value=-0.2), name="fake")

    monkeypatch.setattr(dtrain, "make_teacher", fake_teacher)
    args = dtrain.parse_with_config(dtrain.build_parser(method, envs=envs_), argv)
    return await dtrain.make_advantage_fn(args=args, backend=None, tokenizer=_MarkerTokenizer(),
                                          template_fn=_template)


@pytest.mark.parametrize("extra, marker", [
    (["--base_model", "Qwen/Qwen3.5-9B", "--template", "hf"], 1002),
    (["--base_model", "openai/gpt-oss-20b", "--template", "gpt_oss"], 1005),
    (["--base_model", "openai/gpt-oss-20b", "--template", "hf"], 1005),  # harmony via HF template
])
def test_opd_honors_answer_only(extra, marker, monkeypatch):
    common = extra + ["--env_type", "ifeval", "--distill_answer_only", "--teacher", "base",
                      "--logprob_check_samples", "0"]
    opd = asyncio.run(_make_fn(common, "opd", monkeypatch))
    assert isinstance(opd.context, dctx.SameContext)
    assert opd.answer_marker == [marker] and opd.think_end_marker == [marker]
    # Reasoning tokens get zero distillation advantage; only the answer span is distilled.
    act = [ord("r"), ord("r"), marker, ord("a"), ord("b")]
    t = SimpleNamespace(obs_tokens=[ord("Q")], act_tokens=act, act_logprobs=[-0.5] * 5,
                        reward=1.0, done=True, env_type="ifeval", advantage=0.0, info=None)
    flat = asyncio.run(opd([[[t]]], step=0))
    assert flat[0].advantage == pytest.approx([0.0, 0.0, 0.0, 0.3, 0.3])


def test_opd_answer_only_off_by_default_and_flags_wired(monkeypatch):
    base = ["--base_model", "Qwen/Qwen3.5-9B", "--template", "hf", "--env_type", "ifeval",
            "--teacher", "base", "--teacher_temperature", "0.5", "--logprob_check_samples", "0"]
    fn = asyncio.run(_make_fn(base, "opd", monkeypatch))
    assert (fn.answer_marker, fn.skip_truncated, fn.reasoning_markers, fn.adv_norm) == (
        None, False, None, "none")
    fn = asyncio.run(_make_fn(base + ["--distill_skip_truncated", "--distill_adv_norm", "rms",
                                      "--sdpo_lambda", "0.5"], "opd", monkeypatch))
    assert (fn.skip_truncated, fn.reasoning_markers, fn.adv_norm, fn.task_lambda) == (
        True, ([1001], [1002]), "rms", 0.5)


# --- length-bias diagnostics ------------------------------------------------------------


def test_boundary_diagnostics_at_think_end_and_stop_token():
    marker = _TOK.encode("|F|")
    # Teacher dislikes '|' (the marker's first token) and '$' (the stop token).
    lp = {ord("|"): -3.0, ord("$"): -2.5}
    client = _FakeClient(fn=lambda prompt: [None] + [lp.get(t, -0.5) for t in prompt[1:]])
    fn = _fn(client=client, think_end_marker=marker)
    group = [_ep("Q", "r|F|a$", reward=1.0, truncated=False),
             _ep("Q", "rr|F|b$", reward=0.0, truncated=False),
             _ep("Q", "rrrr", reward=0.0, truncated=True)]   # no marker, no stop token
    asyncio.run(fn([group], step=0))
    m = fn.pop_step_metrics()
    assert m["distill/adv_at_think_end"] == pytest.approx(-2.5)  # -3.0 - (-0.5)
    assert m["distill/num_think_end"] == 2
    assert m["distill/adv_at_eos"] == pytest.approx(-2.0)        # -2.5 - (-0.5)
    assert m["distill/num_eos"] == 2
    plain = _fn()
    asyncio.run(plain([[_ep("Q", "ab", reward=0.0)]], step=0))
    m = plain.pop_step_metrics()
    assert "distill/adv_at_think_end" not in m and m["distill/num_eos"] == 0
