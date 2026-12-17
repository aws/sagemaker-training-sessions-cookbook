"""Offline checkpoint evaluation: statistics, target discovery, config re-parse, a mock run."""

import asyncio
import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.test_backend_loop import MockBackend, _SampleResult, _Seq
from training_sessions_cookbook.eval import checkpoints as ev


def test_pass_at_k_matches_closed_forms():
    assert ev.pass_at_k(16, 0, 4) == 0.0
    assert ev.pass_at_k(16, 16, 4) == 1.0
    assert ev.pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert ev.pass_at_k(4, 1, 4) == 1.0
    # 1 - C(n-c, k) / C(n, k)
    assert ev.pass_at_k(16, 3, 4) == pytest.approx(1 - math.comb(13, 4) / math.comb(16, 4))
    with pytest.raises(ValueError):
        ev.pass_at_k(4, 1, 5)


def test_summarize_reports_avg_ci_and_pass_at_k():
    groups = [[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]]
    s = ev.summarize(groups, ks=(1, 2))
    assert s["num_prompts"] == 3 and s["samples_per_prompt"] == 4
    assert s["avg@4"] == pytest.approx(0.5)
    lo, hi = s["avg@4_ci95"]
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0
    assert s["pass@1"] == pytest.approx(0.5)
    assert s["pass@4"] == pytest.approx(2 / 3)
    assert set(s) >= {"pass@2"}
    # Fractional rewards below the threshold are not counted as correct.
    assert ev.summarize([[0.9, 1.0]], success_threshold=1.0)["pass@1"] == pytest.approx(0.5)
    assert ev.summarize([])["num_prompts"] == 0


def test_bootstrap_ci_is_deterministic_and_degenerate_when_constant():
    assert ev.bootstrap_ci([0.5] * 10) == (0.5, 0.5)
    assert ev.bootstrap_ci([0, 1, 0, 1]) == ev.bootstrap_ci([0, 1, 0, 1])


def test_checkpoint_targets_reads_sampler_weights_only(tmp_path):
    rows = [
        {"name": "rolling-10", "step": 10, "state_path": "arn:s10"},                 # state only
        {"name": "periodic-25", "step": 25, "state_path": "arn:s25", "sampler_path": "arn:w25"},
        {"name": "periodic-50", "step": 50, "state_path": "arn:s50", "sampler_path": "arn:w50"},
        {"name": "final", "step": 99, "final": True, "state_path": "arn:sf", "sampler_path": "arn:wf"},
    ]
    (tmp_path / "checkpoints.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    targets = ev.checkpoint_targets(str(tmp_path), include_base=True)
    assert [(t["label"], t["arn"]) for t in targets] == [
        ("base", None), ("step-25", "arn:w25"), ("step-50", "arn:w50"), ("final", "arn:wf")]
    assert [t["label"] for t in ev.checkpoint_targets(str(tmp_path), steps={50, "final"})] == [
        "step-50", "final"]


def test_build_eval_args_reparses_rl_and_distill_configs(tmp_path):
    rl_cfg = {"base_model": "openai/gpt-oss-20b", "env_type": "gsm8k", "lora_rank": 32,
              "max_tokens": 1024, "git_hash": "abc"}
    p = tmp_path / "rl.json"
    p.write_text(json.dumps(rl_cfg))
    args = ev.build_eval_args(str(p), ["--val_samples_per_prompt", "16", "--val_temperature", "0.6"])
    assert (args.val_samples_per_prompt, args.val_temperature, args.lora_rank) == (16, 0.6, 32)
    opd = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "training_sessions_cookbook/recipes/recover_if/configs/"
                       "opd_recover_qwen3_6_27b.json")
    dargs = ev.build_eval_args(opd, [])
    assert dargs.distill_method == "opd" and dargs.env_type == "ifeval"


class _EvalTc:
    """Training client stand-in: records sampling-path binds, answers correctly only for 'arn:good'."""

    def __init__(self, backend):
        self.backend = backend
        self.loaded = []

    def load_weights_for_sampling(self, arn):
        self.loaded.append(arn)

    def create_sampling_client(self, model_package_arn=""):
        answer = "#### 42" if model_package_arn == "arn:good" else "#### 7"
        tok = self.backend.tokenizer

        class _Client:
            def sample(self, prompt, num_samples=1, sampling_params=None):
                toks = tok.encode(answer)
                return _SampleResult([_Seq(tokens=toks, logprobs=[-0.1] * len(toks))])

        return _Client()


def test_evaluate_targets_scores_each_checkpoint(tmp_path):
    val = tmp_path / "val.jsonl"
    val.write_text("".join(json.dumps({"question": f"q{i}", "answer": "42"}) + "\n" for i in range(5)))
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"base_model": "Qwen/Qwen3-8B", "env_type": "gsm8k",
                               "template": "qwen3_general", "val_dataset_path": str(val)}))
    args = ev.build_eval_args(str(cfg), ["--val_samples_per_prompt", "4"])
    backend = MockBackend()
    backend.training_client = _EvalTc(backend)
    targets = [{"step": ev.BASE_STEP, "label": "base", "arn": None},
               {"step": 50, "label": "step-50", "arn": "arn:good"}]
    out = tmp_path / "eval"
    records = asyncio.run(ev.evaluate_targets(args, targets, str(out), backend=backend, ks=(1, 4)))
    assert backend.training_client.loaded == ["arn:good"]
    assert [r["avg@4"] for r in records] == [0.0, 1.0]
    assert records[1]["pass@4"] == 1.0 and records[1]["num_prompts"] == 5
    lines = [json.loads(line) for line in (out / "eval.jsonl").read_text().splitlines()]
    assert [line["label"] for line in lines] == ["base", "step-50"]
    examples = [json.loads(line)
                for line in (out / "validation_examples.jsonl").read_text().splitlines()]
    assert len(examples) == 2 * 5 * 4 and {e["step"] for e in examples} == {-1, 50}


def test_cli_requires_something_to_evaluate(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"base_model": "Qwen/Qwen3-8B", "env_type": "gsm8k"}))
    with pytest.raises(SystemExit):
        ev.main(["--config", str(cfg)])


def test_bind_sampling_weights_falls_back_to_private_sdk_method():
    """sagemaker-train 1.19 only has the private ``_load_weights_for_sampling``."""
    from training_sessions_cookbook.service.session import bind_sampling_weights

    class PrivateOnly:
        def __init__(self):
            self.bound = []

        def _load_weights_for_sampling(self, arn):
            self.bound.append(arn)
            return "ok"

    tc = PrivateOnly()
    assert bind_sampling_weights(tc, "arn:x") == "ok"
    assert tc.bound == ["arn:x"]

    class Public(PrivateOnly):
        def load_weights_for_sampling(self, arn):
            self.bound.append(("public", arn))

    tc = Public()
    bind_sampling_weights(tc, "arn:y")
    assert tc.bound == [("public", "arn:y")]


# --- subset selection --------------------------------------------------------


def _run_folder(tmp_path, **config):
    """A run folder: gsm8k config, three checkpoints in checkpoints.jsonl."""
    val = tmp_path / "val.jsonl"
    val.write_text("".join(json.dumps({"question": f"q{i}", "answer": "42"}) + "\n" for i in range(5)))
    run = tmp_path / "run"
    run.mkdir()
    cfg = {"base_model": "Qwen/Qwen3-8B", "env_type": "gsm8k", "template": "qwen3_general",
           "val_dataset_path": str(val), "backend": "service", "run_name": "svc",
           "num_rollout_workers": 64, **config}
    (run / "config.json").write_text(json.dumps(cfg))
    root = "arn:aws:sagemaker:us-west-2:111122223333:model-package/cookbook"
    rows = [
        {"name": "000010", "step": 10, "state_path": f"{root}/state-000010",
         "sampler_path": f"{root}/sampler-000010"},
        {"name": "000020", "step": 20, "state_path": f"{root}/state-000020",
         "sampler_path": f"{root}/sampler-000020"},
        {"name": "final", "step": 29, "final": True, "state_path": f"{root}/state-final",
         "sampler_path": f"{root}/sampler-final"},
    ]
    (run / "checkpoints.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run, root


def test_selectors_pick_checkpoints_by_name_label_or_step(tmp_path):
    run, root = _run_folder(tmp_path)
    assert ev.parse_selectors("base, 000010,final") == {"base", "000010", 10, "final"}

    def labels(text):
        return [t["label"] for t in ev.checkpoint_targets(str(run), steps=ev.parse_selectors(text))]

    assert labels("000010,final") == ["step-10", "final"]
    assert labels("20") == labels("step-20") == labels("000020") == ["step-20"]
    assert ev.checkpoint_targets(str(run), steps=set()) == []
    assert ev.checkpoint_targets(str(run), steps={10})[0]["arn"] == f"{root}/sampler-000010"
    assert ev.unmatched_selectors(str(run), "base,000010,000030,step-99,final") == [
        "000030", "step-99"]


def test_cli_rejects_selectors_that_match_no_checkpoint(tmp_path):
    run, _ = _run_folder(tmp_path)
    with pytest.raises(SystemExit, match="000030"):
        ev.main(["--run_folder", str(run), "--checkpoints", "base,000030"])


# --- service ----------------------------------------------------------------


def test_service_eval_binds_arns_through_the_session(tmp_path, monkeypatch):
    val = tmp_path / "val.jsonl"
    val.write_text("".join(json.dumps({"question": f"q{i}", "answer": "42"}) + "\n" for i in range(3)))
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({
        "base_model": "Qwen/Qwen3-8B", "env_type": "gsm8k", "template": "qwen3_general",
        "val_dataset_path": str(val), "backend": "service", "run_name": "svc"}))
    rows = [{"name": "000015", "step": 15, "state_path": "arn:s15", "sampler_path": "arn:w15"},
            {"name": "final", "step": 29, "final": True, "state_path": "arn:sf",
             "sampler_path": "arn:good"}]
    (run / "checkpoints.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    backend = MockBackend()
    backend.training_client = _EvalTc(backend)
    backend.delete_session = lambda: backend.calls.append(("delete_session", None))
    opened = []
    monkeypatch.setattr(ev, "_open_backend", lambda args: opened.append(args) or backend)
    records = ev.main(["--run_folder", str(run), "--include_base", "--samples", "2"])
    assert len(opened) == 1 and opened[0].backend == "service"
    assert backend.training_client.loaded == ["arn:w15", "arn:good"]
    assert [(r["label"], r["arn"], r["avg@2"]) for r in records] == [
        ("base", None, 0.0), ("step-15", "arn:w15", 0.0), ("final", "arn:good", 1.0)]
    assert ("delete_session", None) in backend.calls and backend.closed
    assert len((run / "eval" / "eval.jsonl").read_text().splitlines()) == 3
