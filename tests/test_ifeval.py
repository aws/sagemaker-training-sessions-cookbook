"""Instruction-following env, IFEval checkers/metrics, and the recover_if recipe wiring.

Never contacts the service or the HF Hub: checkers run on crafted responses,
the env and validation hooks on in-memory rows, the loop on the mock backend.
"""

import asyncio
import json
import logging
import os
from types import SimpleNamespace

import pytest

from tests.test_backend_loop import MockBackend, _args
from training_sessions_cookbook.distill import context as dctx
from training_sessions_cookbook.distill import train as dtrain
from training_sessions_cookbook.rl import envs
from training_sessions_cookbook.rl import train as rl
from training_sessions_cookbook.rl.dataset import _build_val_dataset
from training_sessions_cookbook.rl.envs import ifeval
from training_sessions_cookbook.rl.envs import ifeval_checks as ck
from training_sessions_cookbook.rl.runstate import run_artifacts
from training_sessions_cookbook.rl.validation import ValidationRunner

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RECIPE = os.path.join(_ROOT, "training_sessions_cookbook", "recipes", "recover_if")


def _one(iid, response, **kwargs):
    """``(ok, message)`` of a single strict check."""
    row = {"instruction_id_list": [iid], "kwargs": [kwargs]}
    (got_id, ok, message), = ck.check(row, response)
    assert got_id == iid
    return ok, message


# === Checkers: one pass and one fail per instruction type =====================

_LANGDETECT = pytest.mark.skipif(not ck.langdetect_available(), reason="langdetect not installed")

_ENGLISH = ("The quick brown fox jumps over the lazy dog while the farmer watches "
            "from the porch and drinks his morning coffee.")
_FRENCH = ("Le renard brun rapide saute par-dessus le chien paresseux pendant que "
           "le fermier regarde depuis le porche et boit son cafe du matin.")

# (instruction_id, kwargs, passing response, failing response, failure substring)
CASES = [
    ("keywords:existence", {"keywords": ["apple", "pear"]},
     "An apple and a pear.", "An apple only.", "'pear'"),
    ("keywords:frequency", {"keyword": "cat", "frequency": 3, "relation": "at least"},
     "cat cat cat", "cat cat", "appears 2 times; it must appear at least 3 times"),
    ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "less than"},
     "one cat", "cat cat", "appears 2 times; it must appear fewer than 2 times"),
    ("keywords:forbidden_words", {"forbidden_words": ["bad"]},
     "A good badge.", "A bad day.", "forbidden word(s) 'bad'"),
    ("keywords:letter_frequency", {"letter": "z", "let_frequency": "2", "let_relation": "at least"},
     "zz top", "z top", "letter 'z' appears 1 time; it must appear at least 2 times"),
    ("length_constraints:number_sentences", {"num_sentences": 3, "relation": "less than"},
     "One. Two.", "One. Two. Three.", "has 3 sentences; it must have fewer than 3"),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2},
     "First.\n***\nSecond.", "Only one.", "has 1 paragraph(s)"),
    ("length_constraints:number_words", {"num_words": 300, "relation": "less than"},
     "word " * 299, "word " * 312, "Response has 312 words; it must have fewer than 300."),
    ("length_constraints:nth_paragraph_first_word",
     {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "then"},
     "First part.\n\nThen, the second.", "First part.\n\nNext, the second.",
     "Paragraph 2 starts with 'next'; it must start with 'then'."),
    ("detectable_content:number_placeholders", {"num_placeholders": 2},
     "Meet at [place] on [date].", "Meet at [place].", "has 1 placeholder(s)"),
    ("detectable_content:postscript", {"postscript_marker": "P.S."},
     "Hello.\nP.S. bye", "Hello.", "no postscript starting with 'P.S.'"),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2},
     "* one\n* two", "* one\n* two\n- three", "has 3 markdown bullet point(s)"),
    ("detectable_format:constrained_response", {},
     "My answer is yes.", "Sure thing.", "required options"),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2},
     "*one* and *two*", "*one* only", "has 1 highlighted section(s)"),
    ("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2},
     "Section 1\na\nSection 2\nb", "Section 1\na", "has 1 section(s) marked 'Section X'"),
    ("detectable_format:json_format", {},
     '```json\n{"a": 1}\n```', "{a: 1}", "not valid JSON"),
    ("detectable_format:title", {},
     "<<My Title>>\nBody", "My Title\nBody", "no title"),
    ("combination:two_responses", {},
     "Answer one.\n******\nAnswer two.", "Same.\n******\nSame.", "identical"),
    ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."},
     "Say hi. Hi!", "Hi! Say hi.", "repeating the request"),
    ("startend:end_checker", {"end_phrase": "Any other questions?"},
     "Done. Any other questions?", "Any other questions? Done.", "must end with the exact phrase"),
    ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"},
     "THIS IS loud", "THIS is quiet", "has 1 words in all capital letters; it must have at least 2"),
    ("punctuation:no_comma", {}, "No commas here.", "One, two, three.", "contains 2 comma(s)"),
    ("startend:quotation", {}, '"Quoted."', "Not quoted.", "double quotation marks"),
]


@pytest.mark.parametrize("iid,kwargs,good,bad,needle", CASES, ids=[c[0] for c in CASES])
def test_checker_pass_and_fail_messages(iid, kwargs, good, bad, needle):
    assert _one(iid, good, **kwargs) == (True, "")
    ok, message = _one(iid, bad, **kwargs)
    assert not ok and needle in message


@_LANGDETECT
def test_language_checkers():
    assert _one("language:response_language", _FRENCH, language="fr") == (True, "")
    ok, message = _one("language:response_language", _ENGLISH, language="fr")
    assert not ok and "English ('en', detected)" in message and "French ('fr')" in message
    assert _one("change_case:english_capital", _ENGLISH.upper())[0]
    ok, message = _one("change_case:english_capital", _ENGLISH)
    assert not ok and "lowercase letter(s)" in message
    assert _one("change_case:english_lowercase", _ENGLISH.lower())[0]
    assert not _one("change_case:english_lowercase", _ENGLISH)[0]


def test_every_ifeval_type_is_covered():
    assert len(ck.SUPPORTED_INSTRUCTIONS) == 25
    tested = {c[0] for c in CASES} | ck.LANGDETECT_INSTRUCTIONS
    assert tested == ck.SUPPORTED_INSTRUCTIONS


def test_empty_response_fails_and_bad_kwargs_raise():
    assert _one("punctuation:no_comma", "   ") == (False, "Response is empty.")
    with pytest.raises(ValueError):
        _one("length_constraints:number_words", "a b", num_words=3, relation="about")
    with pytest.raises(ValueError):
        _one("length_constraints:number_words", "a b", relation="at least")
    with pytest.raises(ValueError):
        ck.check({"instruction_id_list": ["last_word:last_word_answer"], "kwargs": [{}]}, "x")


def test_letter_frequency_counts_non_letters_deterministically():
    # The reference swaps a non-letter for a random letter (IFEval asks for '#').
    assert _one("keywords:letter_frequency", "# a # b # c # d",
                letter="#", let_frequency=4, let_relation="at least") == (True, "")


def test_keyword_that_is_not_a_regex_matches_literally():
    assert _one("keywords:existence", "I write C++ daily.", keywords=["C++"])[0]


def test_sentence_counter_falls_back_to_regex(monkeypatch):
    monkeypatch.setattr(ck, "_punkt", lambda: None)
    assert ck.tokenizer_backend() == "regex"
    assert ck.count_sentences("Dr. Smith arrived. He sat down! Why?") == 3
    assert ck.word_tokenize("DON'T stop-me now") == ["DON'T", "stop-me", "now"]


def test_loose_check_forgives_markdown_and_first_line():
    row = {"instruction_id_list": ["startend:quotation", "punctuation:no_comma"],
           "kwargs": [{}, {}]}
    response = 'Sure, here it is:\n"**Quoted** text"'
    assert [ok for _, ok, _ in ck.check(row, response)] == [False, False]
    assert [ok for _, ok, _ in ck.check_loose(row, response)] == [True, True]
    assert len(ck.loose_variants("a\nb\nc")) == 8


# === Row shapes ==============================================================

_IFTRAIN_ROW = {
    "key": "k1",
    "messages": [{"role": "user", "content": "Write about cats. Answer with less than 5 words."}],
    "ground_truth": ("[{'instruction_id': ['length_constraints:number_words', "
                     "'last_word:last_word_answer'], 'kwargs': [{'num_words': '5', "
                     "'relation': 'less than'}, {'last_word': 'brief'}]}]"),
}
_IFTRAIN_SUPPORTED = {
    "key": "k2",
    "messages": [{"role": "user", "content": "Describe dogs without commas."}],
    "ground_truth": "[{'instruction_id': ['punctuation:no_comma'], 'kwargs': [None]}]",
}
_IFEVAL_ROW = {
    "key": 7, "prompt": "List two fruits. Do not use commas.",
    "instruction_id_list": ["punctuation:no_comma", "detectable_format:number_bullet_lists"],
    "kwargs": [{"num_bullets": None}, {"num_bullets": 2, "language": None}],
}


def test_normalize_row_shapes():
    row = ifeval.normalize_row(_IFTRAIN_ROW)
    assert row["question"].startswith("Write about cats")
    assert row["answer"]["kwargs"][0] == {"num_words": 5, "relation": "less than"}
    row = ifeval.normalize_row(_IFEVAL_ROW)
    assert row["id"] == "7" and row["answer"]["kwargs"] == [{}, {"num_bullets": 2}]
    assert ifeval.normalize_row(row) == row  # idempotent on the env shape


def test_prepare_rows_filters_and_reports_coverage():
    rows, stats = ifeval.prepare_rows([_IFTRAIN_ROW, _IFTRAIN_SUPPORTED], constraint_filter="all")
    assert [r["id"] for r in rows] == ["k2"]
    assert stats["rows_in"] == 2 and stats["rows_kept"] == 1 and stats["row_coverage"] == 0.5
    assert stats["unsupported_top"] == {"last_word:last_word_answer": 1}
    rows, stats = ifeval.prepare_rows([_IFTRAIN_ROW, _IFTRAIN_SUPPORTED], constraint_filter="any")
    assert len(rows) == 2
    assert rows[0]["answer"]["instruction_id_list"] == ["length_constraints:number_words"]
    assert stats["instruction_coverage"] == pytest.approx(2 / 3)


def test_prepare_rows_drops_language_rows_without_langdetect():
    row = {"prompt": "p", "instruction_id_list": ["language:response_language"],
           "kwargs": [{"language": "fr"}]}
    assert ifeval.prepare_rows([row], allow_langdetect=False)[0] == []


def test_response_text_strips_reasoning_and_end_tokens():
    assert ifeval.response_text("<think>plan</think>\n\nAnswer.<|im_end|>") == "Answer."
    harmony = ("<|channel|>analysis<|message|>thinking<|end|><|start|>assistant"
               "<|channel|>final<|message|>Final answer.<|return|>")
    assert ifeval.response_text(harmony) == "Final answer."
    assert ifeval.response_text("<|channel|>analysis<|message|>never finished") == ""
    assert ifeval.response_text("<think>never finished") == ""


# === Env =====================================================================


def _env_row():
    return ifeval.normalize_row({
        "prompt": "Write one sentence. Do not use commas. Wrap it in quotes.",
        "instruction_id_list": ["punctuation:no_comma", "startend:quotation"],
        "kwargs": [{}, {}],
    })


@pytest.mark.parametrize("mode,reward", [("strict", 0.0), ("fraction", 0.5)])
def test_env_reward_modes_and_feedback(mode, reward):
    row = _env_row()
    env = ifeval.IFEvalEnv(reward_mode=mode)
    env.assign_problem(row["question"], row["answer"])
    obs, info = env.reset()
    assert obs == row["question"] and info == {"env_type": "ifeval"}
    _, r, term, trunc, info = env.step("One sentence.<|im_end|>")  # no comma, unquoted
    assert (r, term, trunc, info["passed"]) == (reward, True, True, False)
    assert info["feedback"] == info["metrics"]["feedback"]
    assert info["feedback"] == ("The response violated 1 of 2 instructions:\n"
                                "- Response is not wrapped in double quotation marks.")
    assert info["metrics"]["frac_followed"] == 0.5


def test_env_pass_has_empty_feedback():
    row = _env_row()
    env = ifeval.IFEvalEnv()
    env.assign_problem(row["question"], row["answer"])
    env.reset()
    _, r, _, _, info = env.step('"One sentence only."')
    assert r == 1.0 and info["passed"] and info["feedback"] == ""
    assert isinstance(env, envs.Env)


def _stepped(response, truncated, **kw):
    row = _env_row()
    env = ifeval.IFEvalEnv(**kw)
    env.assign_problem(row["question"], row["answer"])
    env.reset()
    env.note_truncated(truncated)
    return env, env.step(response)[1:]


def test_a_truncated_response_keeps_its_grade_until_truncation_reward_is_set():
    """Off by default: every result measured so far graded truncated responses on their text."""
    env, (r, _, _, info) = _stepped('"One sentence only."', True)
    assert env.truncation_reward is None
    assert (r, info["passed"], info["truncated"]) == (1.0, True, True)
    assert "graded_reward" not in info


def test_truncation_reward_replaces_the_grade_of_a_looping_response():
    """The non-termination penalty. A response that loops and is then cut can still satisfy every
    constraint it mentions and score 1.0, which is why GRPO alone barely moved the 19.5% rate."""
    _, (r, _, _, info) = _stepped('"One sentence only."', True, truncation_reward=-0.1)
    assert r == -0.1
    assert info["graded_reward"] == 1.0   # what it would have scored: the credit being withdrawn
    assert info["passed"] is False        # it never finished, so it did not pass
    assert info["truncated"] is True


def test_truncation_reward_leaves_a_response_that_terminated_alone():
    _, (r, _, _, info) = _stepped('"One sentence only."', False, truncation_reward=-0.1)
    assert (r, info["passed"], info["truncated"]) == (1.0, True, False)
    assert "graded_reward" not in info


def test_the_truncation_flag_does_not_leak_into_the_next_episode():
    row = _env_row()
    env = ifeval.IFEvalEnv(truncation_reward=-0.1)
    env.assign_problem(row["question"], row["answer"])
    env.reset()
    env.note_truncated(True)
    assert env.step('"One sentence only."')[1] == -0.1
    env.assign_problem(row["question"], row["answer"])
    env.reset()
    assert env.step('"One sentence only."')[1] == 1.0


def test_truncation_reward_reaches_the_ifeval_env_from_the_cli():
    from training_sessions_cookbook.rl import train as rl
    base = ["--base_model", "Qwen/Qwen3.5-9B", "--env_type", "ifeval"]
    args = rl.parse_with_config(rl.build_parser(envs=("ifeval",)), base)
    assert args.truncation_reward is None
    args = rl.parse_with_config(rl.build_parser(envs=("ifeval",)),
                                base + ["--truncation_reward", "-0.1"])
    assert args.truncation_reward == -0.1


def test_truncation_reward_is_defined_once_across_envs():
    """It lives in the shared rollout group: a per-env definition would collide here."""
    from training_sessions_cookbook.rl import train as rl
    args = rl.parse_with_config(
        rl.build_parser(envs=("ifeval", "gsm8k", "code_rl")),
        ["--base_model", "Qwen/Qwen3.5-9B", "--env_type", "ifeval", "--truncation_reward", "-0.2"])
    assert args.truncation_reward == -0.2


def test_feedback_reaches_sdpo_context():
    row = _env_row()
    env = ifeval.IFEvalEnv()
    env.assign_problem(row["question"], row["answer"])
    env.reset()
    _, _, _, _, info = env.step("Yes, unquoted.")
    text = dctx.sandbox_feedback(info)
    assert "comma" in text and "quotation" in text
    # The generic top-level path works for envs that only set step_info["feedback"].
    assert dctx.sandbox_feedback({"feedback": "too long"}) == "too long"


# === IFEval metrics ==========================================================


def test_ifeval_metrics_strict_loose_prompt_and_instruction_level():
    rows = [ifeval.normalize_row(r) for r in (
        {"prompt": "a", "instruction_id_list": ["punctuation:no_comma", "startend:quotation"],
         "kwargs": [{}, {}]},
        {"prompt": "b", "instruction_id_list": ["detectable_format:title"], "kwargs": [{}]},
    )]
    responses = [
        'Here you go:\n"no commas"',  # strict: comma ok, quote fails; loose: both ok
        "<<Title>> body",             # strict and loose ok
    ]
    report = ifeval.ifeval_report(rows, responses)
    assert report["prompt_strict"] == 0.5
    assert report["prompt_loose"] == 1.0
    assert report["inst_strict"] == pytest.approx(2 / 3)
    assert report["inst_loose"] == 1.0
    assert report["by_category"]["startend"] == {"strict": 0.0, "loose": 1.0, "count": 1}
    assert report["by_instruction"]["detectable_format:title"]["strict"] == 1.0
    assert ifeval.ifeval_val_reward(rows[0], responses[0]) == 0.0
    assert ifeval.ifeval_val_reward(rows[1], responses[1], SimpleNamespace()) == 1.0


def test_instruction_level_is_a_micro_average():
    scores = [{"prompt_strict": 1.0, "prompt_loose": 1.0, "inst_strict_followed": 1.0,
               "inst_loose_followed": 1.0, "inst_total": 1.0},
              {"prompt_strict": 0.0, "prompt_loose": 0.0, "inst_strict_followed": 0.0,
               "inst_loose_followed": 0.0, "inst_total": 3.0}]
    agg = ifeval.aggregate_ifeval(scores)
    assert agg["ifeval_inst_strict"] == 0.25 and agg["ifeval_prompt_strict"] == 0.5


# === Registry, validation hook, loop =========================================


def test_registry_hooks_and_cli_flags():
    assert "ifeval" in envs.registered_envs()
    assert envs.env_val_dataset_builder("ifeval") is not None
    assert envs.env_val_score("ifeval") is not None
    args = rl.build_parser(envs=("ifeval",)).parse_args(["--base_model", "m"])
    assert (args.env_type, args.ifeval_reward, args.ifeval_constraints, args.ifeval_val) == (
        "ifeval", "strict", "all", "none")
    assert args.ifeval_train_dataset == "allenai/IF_multi_constraints_upto5"
    assert _build_val_dataset(args) is None  # --ifeval_val none


def test_val_dataset_builder_loads_ifeval(monkeypatch):
    monkeypatch.setattr(ifeval, "_load_hf_rows", lambda name, split="train": [_IFEVAL_ROW] * 3)
    monkeypatch.setattr(ifeval, "langdetect_available", lambda: True)
    args = rl.build_parser(envs=("ifeval",)).parse_args(
        ["--base_model", "m", "--ifeval_val", "ifeval", "--val_max_prompts", "2"])
    rows = _build_val_dataset(args)
    assert len(rows) == 2 and rows[0]["question"] == _IFEVAL_ROW["prompt"]


def test_env_factory_publishes_filtered_rows(monkeypatch):
    monkeypatch.setattr(ifeval, "_load_hf_rows",
                        lambda name, split="train": [_IFTRAIN_ROW, _IFTRAIN_SUPPORTED])
    args = rl.build_parser(envs=("ifeval",)).parse_args(["--base_model", "m"])
    factory = envs.get_env_factory("ifeval", args)
    from training_sessions_cookbook.rl.runstate import shared_dataset

    assert [r["id"] for r in shared_dataset(args)] == ["k2"]
    assert isinstance(factory(), ifeval.IFEvalEnv)


class _ValBackend:
    """Echoes a canned answer per prompt (quoted = follows the quotation rule)."""

    def __init__(self):
        from tests.test_backend_loop import _MockTokenizer

        self.tokenizer = _MockTokenizer()

    def make_sampling_params(self, **kwargs):
        return kwargs

    def wrap_prompt(self, tokens):
        return list(tokens)

    async def sample_async(self, client, prompt, *, num_samples=1, sampling_params=None):
        from tests.test_backend_loop import _SampleResult, _Seq

        text = self.tokenizer.decode(prompt)
        answer = '"quoted"' if "first" in text else "bare"
        toks = self.tokenizer.encode(answer)
        return _SampleResult([_Seq(tokens=toks, logprobs=[0.0] * len(toks))])


def test_validation_runner_scores_ifeval_through_registry_hooks(tmp_path):
    rows = [ifeval.normalize_row({"prompt": f"{name} prompt", "instruction_id_list":
                                  ["startend:quotation"], "kwargs": [{}]})
            for name in ("first", "second")]
    runner = ValidationRunner(rows, 1, str(tmp_path), "ifeval",
                              env_factory=lambda: ifeval.IFEvalEnv())
    backend = _ValBackend()
    args = SimpleNamespace(max_tokens=16, temperature=1.0, num_rollout_workers=2,
                           val_samples_per_prompt=1)
    metrics = asyncio.run(runner.run_validation(0, None, backend.tokenizer, lambda o: o,
                                                args, backend))
    assert metrics["val/accuracy"] == 0.5
    with open(os.path.join(str(tmp_path), "validation_examples.jsonl")) as f:
        records = [json.loads(line) for line in f]
    assert [r["reward"] for r in records] == [1.0, 0.0]


def test_run_training_on_ifeval(tmp_path):
    rows = [ifeval.normalize_row({"prompt": "Q", "instruction_id_list": ["punctuation:no_comma"],
                                  "kwargs": [{}]})] * 4
    args = _args(tmp_path, env_type="ifeval", ifeval_reward="strict", max_steps=2, max_turns=1)
    backend = MockBackend(answer_text="no commas at all")
    asyncio.run(rl.run_training(
        args, backend, rows, tokenizer=backend.tokenizer,
        env_factory=lambda: ifeval.IFEvalEnv(), template_fn=rl.apply_qwen3_general,
    ))
    with open(run_artifacts(args).metrics_path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    assert records[0]["rollout/reward_mean"] == 1.0


# === distill: the T=1 warning and SDPO wiring ================================

_REQUIRED = ["--base_model", "Qwen/Qwen3.6-27B"]
_SAME_MODEL_WARNING = "the teacher is the student's own model"


def _distill(argv, method="opd", caplog=None):
    with caplog.at_level(logging.INFO, logger="training_sessions_cookbook.distill.train"):
        return dtrain.parse_with_config(dtrain.build_parser(method, envs=("ifeval",)),
                                        _REQUIRED + argv)


def test_untempered_base_teacher_warns_without_init_checkpoint(caplog):
    _distill(["--teacher", "base"], caplog=caplog)
    assert _SAME_MODEL_WARNING in caplog.text


def test_untempered_base_teacher_does_not_warn_when_recovering(caplog):
    args = _distill(["--teacher", "base", "--init_from_checkpoint", "arn:sft-state"], caplog=caplog)
    assert args.init_from_checkpoint == "arn:sft-state"
    assert _SAME_MODEL_WARNING not in caplog.text
    assert "recovery distillation" in caplog.text


def test_lagged_teacher_still_warns_with_init_checkpoint(caplog):
    _distill(["--teacher", "lagged", "--init_from_checkpoint", "arn:x"], caplog=caplog)
    assert _SAME_MODEL_WARNING in caplog.text


def test_sdpo_on_ifeval_uses_answer_text_siblings(caplog):
    args = _distill(["--teacher", "base"], method="sdpo", caplog=caplog)

    class Tok:
        def decode(self, tokens, skip_special_tokens=False):
            return "".join(chr(t) for t in tokens)

    ctx = dtrain.build_context(args, tokenizer=Tok(), template_fn=lambda o, tools=None: o)
    assert ctx.solution_fn is dctx.answer_text_solution
    episode = [SimpleNamespace(act_tokens=[ord(c) for c in "<think>x</think>Hi.<|im_end|>"])]
    assert dctx.answer_text_solution(Tok(), episode) == "Hi."


# === Recipe presets and tools ================================================


def test_opd_preset_parses(caplog):
    """Stage 2 (OPD): the pure-distillation form, unclipped, no task term, no reference KL."""
    preset = os.path.join(_RECIPE, "configs", "opd_recover_qwen3_6_27b.json")
    args = _distill(["--config", preset, "--init_from_checkpoint", "arn:sft-state"], caplog=caplog)
    assert (args.env_type, args.distill_method, args.teacher, args.teacher_temperature) == (
        "ifeval", "opd", "base", 1.0)
    assert (args.alpha_task, args.loss, args.clip_mode) == (0.0, "importance_sampling", "none")
    assert (args.ref_kl_coef, args.distill_adv_norm, args.adv_clip) == (0.0, "none", None)
    assert (args.ifeval_val, args.lora_rank, args.lora_alpha) == ("ifeval", 64, 128)
    assert (args.max_tokens, args.truncation_reward) == (16384, -0.1)
    # K=1: 256 prompts x 1 rollout, teacher scoring overlapped with decoding.
    assert (args.batch_size, args.responses_per_prompt) == (256, 1)
    assert (args.advantage_concurrency, args.teacher_max_concurrency) == (64, 64)
    assert _SAME_MODEL_WARNING not in caplog.text


def test_grpo_preset_matches_the_opd_preset_except_for_the_objective():
    """Stage 3 (GRPO baseline): same budget, same env, same optimiser - only the signal differs.

    The one shape difference is how a step's 256 rollouts are drawn: OPD K=1 takes 256 prompts
    x 1 (its advantage needs no group), GRPO 64 x 4 (its advantage is the group baseline)."""
    from training_sessions_cookbook.rl import train as rl

    shared = ("env_type", "ifeval_train_dataset", "ifeval_constraints", "ifeval_reward",
              "ifeval_val", "template", "reasoning", "loss", "temperature", "refresh_every",
              "max_turns", "max_tokens", "num_rollout_workers", "lora_rank", "lora_alpha",
              "learning_rate", "val_every",
              "val_samples_per_prompt", "truncation_reward", "base_model")
    grpo = rl.parse_with_config(
        rl.build_parser(envs=("ifeval",)),
        ["--config", os.path.join(_RECIPE, "configs", "grpo_recover_qwen3_6_27b.json")])
    opd = dtrain.parse_with_config(
        dtrain.build_parser("opd", envs=("ifeval",)),
        ["--config", os.path.join(_RECIPE, "configs", "opd_recover_qwen3_6_27b.json")])
    assert {k: getattr(grpo, k) for k in shared} == {k: getattr(opd, k) for k in shared}
    assert grpo.advantage_mode == "grouped" and not hasattr(grpo, "distill_method")
    assert (grpo.batch_size * grpo.responses_per_prompt
            == opd.batch_size * opd.responses_per_prompt == 256)


def test_sft_preset_parses_with_chat_sft():
    """Stage 1 (damage SFT): the reasoning-off code-SFT pass the recovery stages start from."""
    from training_sessions_cookbook.sft import train as sft

    preset = os.path.join(_RECIPE, "configs", "sft_code_qwen3_6_27b.json")
    args = sft.parse_args(["--config", preset])
    assert args.dataset_path == "data/opencodeinstruct_sft.jsonl"
    assert (args.lora_rank, args.lora_alpha, args.max_steps) == (64, 128, 150)
    assert (args.max_length, args.template, args.reasoning) == (16384, "hf", "off")


def _tool(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, "tools", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prepare_code_sft_keeps_only_passing_solutions():
    tool = _tool("prepare_code_sft")
    rows = [{"input": "q1", "output": "a1", "average_test_score": "1"},
            {"input": "q2", "output": "a2", "average_test_score": "0.9"},
            {"input": "q3", "output": "a3", "average_test_score": "1.0"}]
    out = list(tool.select(rows, max_rows=5))
    assert [c["messages"][0]["content"] for c in out] == ["q1", "q3"]
    assert out[0]["messages"][1] == {"role": "assistant", "content": "a1"}
    assert len(list(tool.select(rows, max_rows=1))) == 1


def test_eval_ifeval_scores_validation_examples(tmp_path):
    tool = _tool("eval_ifeval")
    prompts = tmp_path / "ifeval.jsonl"
    prompts.write_text("\n".join(json.dumps(r) for r in (
        {"key": 1, "prompt": "p1", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        {"key": 2, "prompt": "p2", "instruction_id_list": ["startend:quotation"], "kwargs": [{}]},
    )))
    val = tmp_path / "validation_examples.jsonl"
    val.write_text("\n".join(json.dumps(r) for r in (
        {"step": 0, "prompt": "p1", "response": "a, b", "reward": 0.0},
        {"step": 10, "prompt": "p1", "response": "no commas", "reward": 1.0},
        {"step": 10, "prompt": "p2", "response": '"quoted"', "reward": 1.0},
    )))
    out = tmp_path / "out"
    report = tool.main(["--score_responses", str(val), "--ifeval_jsonl", str(prompts),
                        "--output_dir", str(out)])
    assert report["prompt_strict"] == 1.0  # the last step by default
    report = tool.main(["--score_responses", str(val), "--ifeval_jsonl", str(prompts),
                        "--step", "0"])
    assert report["prompt_strict"] == 0.0  # p2 missing at step 0 -> empty response
    metrics = json.loads((out / "ifeval_metrics.json").read_text())
    assert metrics["num_prompts"] == 2
    lines = (out / "ifeval_responses.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["follow_all_instructions"] is True


def test_eval_ifeval_resolves_model_from_run_folder(tmp_path):
    tool = _tool("eval_ifeval")
    (tmp_path / "checkpoints.jsonl").write_text(
        json.dumps({"name": "final", "step": 9, "state_path": "arn:state",
                    "sampler_path": "arn:sampler"}) + "\n")
    assert tool.resolve_model_arn("base") is None
    assert tool.resolve_model_arn(str(tmp_path)) == "arn:sampler"
    assert tool.resolve_model_arn("arn:explicit") == "arn:explicit"


def test_every_recipe_run_name_is_a_legal_session_name():
    """A dot in --run_name makes CreateTrainingSession fail; the name is run_name-timestamp.

    Caught for real: the 9B and 27B presets carried the model version as
    'qwen3.5-9b' / 'qwen3.6-27b', so every launch died with a ValidationException
    naming only a regex, seconds in, after the dataset had been loaded.
    """
    import glob
    from training_sessions_cookbook.service.session import validate_session_name

    configs = sorted(glob.glob(os.path.join(_ROOT, "training_sessions_cookbook",
                                            "recipes", "*", "configs", "*.json")))
    assert configs, "no recipe configs found"
    for path in configs:
        run_name = json.load(open(path)).get("run_name")
        if run_name is None:
            continue
        validate_session_name(f"{run_name}-1797020317")  # raises on a bad name
