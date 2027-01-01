"""Competition math: the grader, the ``math`` env and its data, and the data tools.

Covers ``rl/envs/math_grader.py`` and ``rl/envs/competition_math.py`` (extraction, normalisation,
numeric and math_verify comparison, local data loading, validation groups, registry hooks),
``tools/download_math_data.py`` (normalisation and cleaning) and the
``math_opd`` entry points.
"""

import asyncio
import importlib.util
import json
import pathlib
import re
import sys
from types import SimpleNamespace

import pytest

from training_sessions_cookbook.distill import train as dtrain
from training_sessions_cookbook.rl import envs
from training_sessions_cookbook.rl import train as rl
from training_sessions_cookbook.rl.envs import competition_math as cm
from training_sessions_cookbook.rl.envs import math_grader as mg
from training_sessions_cookbook.rl.validation import group_metrics, val_groups

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_RECIPES = _ROOT / "training_sessions_cookbook" / "recipes"
_TEACHER = "Qwen/Qwen3.6-27B"
_STUDENTS = {"4b": "Qwen/Qwen3.5-4B", "9b": "Qwen/Qwen3.5-9B"}
_ENV_VARS = ("MATH_DATA_DIR",)


def _write_jsonl(path, rows):
    with open(path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A math data directory in the download tool's format; ``$MATH_DATA_DIR`` points at it."""
    root = tmp_path / "math_data"
    root.mkdir()
    sky = [{"id": f"skywork-{i}", "problem": f"Compute {i} + {i}.", "answer": str(2 * i),
            "source": "train-math-deepscaler"} for i in range(5)]
    sky.append({"id": "skywork-5", "problem": "Find sin(60 deg).", "answer": "\\frac{\\sqrt{3}}{2}",
                "source": "train-math-omnimath"})
    sky.append({"id": "skywork-still", "problem": "Find y.", "answer": "3",
                "source": "train-math-still3"})  # never trained on
    sky.append({"id": "skywork-dup", "problem": "  compute 1 +   1. ", "answer": "2",
                "source": "train-math-deepscaler"})  # case/whitespace duplicate of skywork-1
    _write_jsonl(root / "skywork_or1_math.jsonl", sky)
    for year in ("aime24", "aime25", "aime26"):
        _write_jsonl(root / f"{year}.jsonl", [
            {"id": f"{year}-{i}", "problem": f"{year} problem {i}", "answer": "42", "source": year}
            for i in range(2)])
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MATH_DATA_DIR", str(root))
    return root


def _tool(name):
    sys.path.insert(0, str(_ROOT / "tools"))
    spec = importlib.util.spec_from_file_location(name, _ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- grader --------------------------------------------------------------------------


@pytest.mark.parametrize("response, expected", [
    ("so the answer is \\boxed{277}.", "277"),
    ("\\boxed{1} then \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
    ("nested \\boxed{\\frac{\\sqrt{3}}{2}}", "\\frac{\\sqrt{3}}{2}"),
    ("\\fbox{12}", "12"),
    ("\\boxed 5$", "5"),
    ("last is unbalanced \\boxed{3} \\boxed{4", "3"),
    ("Thinking...\nAnswer: 34", "34"),
    ("**Final Answer:** $\\boxed{7}$", "7"),
    ("<think>try \\boxed{5}</think>\n\nSo \\boxed{6}.", "6"),
    ("<think>try \\boxed{5}</think>\n\nno final box", None),
    ("thinking cut short \\boxed{9}", "9"),
    ("no answer here", None),
])
def test_extract_answer(response, expected):
    assert mg.extract_answer(response) == expected


@pytest.mark.parametrize("pred, gold, ok", [
    ("277", "277", True), ("033", "33", True), ("34.0", "34", True), ("1,000", "1000", True),
    ("m+n=277", "277", True), ("\\text{277}", "277", True), ("277.", "277", True),
    ("\\$5", "5", True), ("90^\\circ", "90", True), ("50\\%", "50", True),
    ("\\dfrac{1}{2}", "\\frac12", True), ("0.5", "1/2", True), ("-\\frac{3}{4}", "-0.75", True),
    ("\\left( 1, 2 \\right)", "(1,2)", True), ("278", "277", False), ("2^{10}", "1024", False),
    ("x", "277", False), (None, "1", False), ("\\frac{1}{0}", "1", False),
])
def test_answers_match_builtin(pred, gold, ok):
    assert mg.answers_match(pred, gold, "builtin") is ok
    assert mg.answers_match(pred, gold, "auto") is ok or not mg.math_verify_available()


def test_score_response_rewards_and_format_penalty():
    assert mg.score_response("\\boxed{42}", "42") == (1.0, {
        "passed": True, "parsed_answer": "42", "expected_answer": "42", "format_ok": True})
    reward, info = mg.score_response("\\boxed{41}", "42", format_penalty=0.5)
    assert reward == 0.0 and info["format_ok"] and not info["passed"]
    reward, info = mg.score_response("I give up", "42", format_penalty=0.5)
    assert reward == -0.5 and not info["format_ok"] and info["parsed_answer"] is None
    with pytest.raises(ValueError):
        mg.answers_match("1", "1", "sympy")


@pytest.fixture
def fake_math_verify(monkeypatch):
    """A ``math_verify`` stand-in that records calls and equates ``\\sqrt{3}/2`` with the gold."""
    calls = []

    def parse(text, parsing_timeout=5):
        calls.append(("parse", text, parsing_timeout))
        return [text.replace(" ", "")]

    def verify(gold, pred, timeout_seconds=5):
        calls.append(("verify", gold, pred, timeout_seconds))
        same = {"\\boxed{\\sqrt{3}/2}", "\\boxed{\\frac{\\sqrt{3}}{2}}"}
        return gold == pred or {gold[0], pred[0]} <= same

    monkeypatch.setitem(sys.modules, "math_verify", SimpleNamespace(parse=parse, verify=verify))
    return calls


def test_math_verify_decides_latex_answers_only(fake_math_verify):
    gold = "\\frac{\\sqrt{3}}{2}"
    assert mg.math_verify_available()
    assert mg.answers_match("\\sqrt{3}/2", gold, "auto")
    # Main thread: math_verify's signal timeouts are on (default 10 s) so a pathological
    # prediction cannot hang the grader.
    assert fake_math_verify and all(c[-1] == 10 for c in fake_math_verify)
    assert not mg.answers_match("\\sqrt{3}/2", gold, "builtin")
    fake_math_verify.clear()
    # Integer gold answers are decided by the exact comparison, whatever is installed.
    assert not mg.answers_match("2^{10}", "1024", "auto") and not fake_math_verify
    assert mg.answers_match("\\sqrt{3}/2", gold, "math_verify")


def test_math_verify_off_the_main_thread_runs_in_a_worker_process(fake_math_verify, monkeypatch):
    # Signal timeouts need a main thread, so off-main-thread grading is sent to a process pool
    # whose worker runs it on its own main thread: the parent records no calls, the verdict holds.
    import threading
    monkeypatch.setenv("MATH_VERIFY_MP_CONTEXT", "fork")  # the child inherits the fake module
    mg._reset_pool()
    gold = "\\frac{\\sqrt{3}}{2}"
    out = {}
    t = threading.Thread(target=lambda: out.update(ok=mg.answers_match("\\sqrt{3}/2", gold, "auto")))
    t.start(); t.join()
    assert out["ok"] is True
    assert not fake_math_verify
    mg._reset_pool()


def test_math_verify_mode_needs_the_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "math_verify", None)  # import fails
    assert not mg.math_verify_available()
    assert not mg.answers_match("\\sqrt{3}/2", "\\frac{\\sqrt{3}}{2}", "auto")
    with pytest.raises(RuntimeError, match="math_verify"):
        mg.answers_match("\\sqrt{3}/2", "\\frac{\\sqrt{3}}{2}", "math_verify")


# --- env and data --------------------------------------------------------------------


def test_env_prompt_and_step():
    env = cm.MathEnv(format_penalty=0.25)
    env.assign_problem("What is 6 x 7?", "42")
    obs, info = env.reset()
    assert obs == ("What is 6 x 7?\n\nPlease reason step by step, and put your final answer "
                   "within \\boxed{}.") and info == {"env_type": "math"}
    _, reward, term, trunc, info = env.step("<think>6*7</think>\nThe answer is \\boxed{42}.")
    assert (reward, term, trunc, info["passed"], info["parsed_answer"]) == (1.0, True, True, True, "42")
    env.assign_problem("What is 6 x 7?", "42")
    env.reset()
    assert env.step("forty-two")[1] == -0.25
    assert isinstance(env, envs.Env)
    with pytest.raises(RuntimeError):
        cm.MathEnv().reset()


def test_train_rows_filter_dedupe_and_shuffle(data_dir):
    rows = cm.load_train_rows(str(data_dir), "skywork", seed=0)
    ids = sorted(r["id"] for r in rows)
    assert ids == [f"skywork-{i}" for i in range(6)]  # STILL-3 dropped, the duplicate kept once
    assert all(r["question"] == r["problem"] for r in rows)
    assert [r["id"] for r in cm.load_train_rows(str(data_dir), "skywork", seed=0)] == [r["id"] for r in rows]
    assert [r["id"] for r in cm.load_train_rows(str(data_dir), "skywork", seed=1)] != [r["id"] for r in rows]
    assert len(cm.load_train_rows(str(data_dir), "skywork", max_prompts=2)) == 2
    for unknown in ("gsm8k", "dapo"):
        with pytest.raises(ValueError):
            cm.load_train_rows(str(data_dir), unknown)


def test_missing_data_points_at_the_download_tool(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_math_data.py"):
        cm.load_train_rows(str(tmp_path), "skywork")


def test_val_rows_pool_years_with_groups(data_dir):
    rows = cm.load_val_rows(str(data_dir), cm.parse_val_sets("aime24,aime25,aime26"))
    assert [r["val_group"] for r in rows] == ["aime24"] * 2 + ["aime25"] * 2 + ["aime26"] * 2
    assert cm.parse_val_sets("none") == [] and cm.parse_val_sets("aime26") == ["aime26"]
    with pytest.raises(ValueError):
        cm.parse_val_sets("aime23")


def test_registry_factory_val_hooks_and_flags(data_dir):
    assert "math" in envs.registered_envs()
    args = rl.parse_with_config(rl.build_parser(envs=("math",)), ["--base_model", "Qwen/Qwen3.5-9B"])
    assert (args.env_type, args.math_train_set, args.math_val,
            args.math_grader, args.math_format_penalty) == (
        "math", "skywork", "aime24,aime25,aime26", "auto", 0.0)
    from training_sessions_cookbook.rl.dataset import _build_val_dataset
    from training_sessions_cookbook.rl.runstate import set_shared_dataset, shared_dataset

    set_shared_dataset(args, [{"question": "builtin gsm8k", "answer": "1"}])
    factory = envs.get_env_factory("math", args)
    rows = shared_dataset(args)
    assert len(rows) == 6 and all(r["id"].startswith("skywork-") for r in rows)
    env = factory()
    env.assign_problem(rows[0]["question"], rows[0]["answer"])
    assert env.reset()[0].startswith(rows[0]["question"])
    val = _build_val_dataset(args)
    assert len(val) == 6 and val_groups(val) == [r["val_group"] for r in val]
    score = envs.env_val_score("math")
    assert score(val[0], "\\boxed{42}", args) == 1.0 and score(val[0], "\\boxed{4}", args) == 0.0
    args.math_val = "none"
    assert _build_val_dataset(args) is None


def test_dataset_path_rows_are_normalised(data_dir, tmp_path):
    path = tmp_path / "filtered.jsonl"
    _write_jsonl(path, [{"id": "a", "problem": "P", "answer": 7, "pass_rate": 0.5}])
    args = rl.parse_with_config(rl.build_parser(envs=("math",)),
                                ["--base_model", "m", "--dataset_path", str(path)])
    from training_sessions_cookbook.rl.dataset import load_dataset
    from training_sessions_cookbook.rl.runstate import set_shared_dataset, shared_dataset

    set_shared_dataset(args, load_dataset(str(path), None))
    envs.get_env_factory("math", args)
    assert shared_dataset(args) == [{"id": "a", "problem": "P", "answer": "7", "pass_rate": 0.5,
                                     "question": "P"}]


def test_group_metrics():
    rows = [{"val_group": "aime24"}, {"val_group": "aime24"}, {"val_group": "aime26"}]
    m = group_metrics(rows, [[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]], 2)
    assert m == {"val/accuracy/aime24": 0.25, "val/pass_at_k/aime24": 0.5,
                 "val/accuracy/aime26": 1.0, "val/pass_at_k/aime26": 1.0}
    assert group_metrics(rows[:2], [[1.0], [0.0]], 1) == {}  # one group: nothing extra
    assert group_metrics([{"question": "q"}] * 2, [[1.0], [0.0]], 1) == {}


# --- download tool -------------------------------------------------------------------


def test_download_tool_cleans_and_normalises(tmp_path, monkeypatch):
    tool = _tool("download_math_data")
    sky = [
        {"data_source": "train-math-deepscaler", "prompt": [{"role": "user", "content": "Find x."}],
         "reward_model": {"ground_truth": json.dumps(["\\frac{1}{2}"])}, "extra_info": {"index": 0}},
        {"data_source": "train-math-still3", "prompt": [{"role": "user", "content": "Find y."}],
         "reward_model": {"ground_truth": json.dumps(["3"])}, "extra_info": {"index": 1}},
        {"data_source": "train-math-numinamath1.5_aops_forum",
         "prompt": [{"role": "user", "content": "Patrick started walking home."}],
         "reward_model": {"ground_truth": json.dumps(["277"])}, "extra_info": {"index": 2}},
    ]
    files = {
        ("math-ai/aime24", "test-00000-of-00001.parquet"): [
            {"id": 60, "problem": "Aya walks.", "solution": "\\boxed{204}", "url": "u"}],
        ("math-ai/aime25", "test.jsonl"): [{"problem": "Bases.", "answer": 70, "id": "0"}],
        ("math-ai/aime26", "aime2026.jsonl"): [
            {"problem": "Patrick started walking home.", "answer": 277, "id": 1},
            {"problem": "Tuples.", "answer": "062", "id": 2}],
        tool.SKYWORK: sky,
        tool.MATH500: [{"problem": "Find the area.", "answer": "\\frac{1}{2}", "unique_id": "test/geometry/1.json"}],
    }
    monkeypatch.setattr(tool, "_download", lambda repo, filename, cache: (repo, filename))
    monkeypatch.setattr(tool, "_read", lambda key: files[key])
    monkeypatch.setattr(tool, "_revision", lambda repo: "rev")
    out = tmp_path / "out"
    manifest = tool.main(["--output_dir", str(out)])

    def rows(name):
        return [json.loads(line) for line in (out / name).read_text().splitlines()]

    assert rows("aime24.jsonl") == [{"id": "aime24-60", "problem": "Aya walks.", "answer": "204",
                                     "source": "aime24", "url": "u"}]
    assert rows("aime25.jsonl")[0]["answer"] == "70"
    assert [r["id"] for r in rows("aime26.jsonl")] == ["aime26-2"]  # I-1 excluded
    assert rows("aime26.jsonl")[0]["answer"] == "62"
    sky_rows = rows("skywork_or1_math.jsonl")
    assert [(r["id"], r["answer"]) for r in sky_rows] == [("skywork-0", "\\frac{1}{2}")]
    assert [d["reason"] for d in manifest["dropped"]["skywork"]] == ["equals evaluation problem aime26-1"]
    assert manifest["dropped"]["skywork_excluded_sources"] == {"train-math-still3": 1}
    assert manifest["files"]["skywork_or1_math.jsonl"]["rows"] == 1
    assert json.loads((out / "manifest.json").read_text())["revisions"][tool.SKYWORK[0]] == "rev"
    assert "dapo_math_17k.jsonl" not in manifest["files"]
    assert rows("math500.jsonl") == [{"id": "math500-test/geometry/1.json", "problem": "Find the area.",
                                      "answer": "\\frac{1}{2}", "source": "math500"}]
    # The env reads what the tool wrote.
    assert [r["id"] for r in cm.load_train_rows(str(out), "skywork")] == ["skywork-0"]


# --- presets and entry points ----------------------------------------------------------


_SHARED = ("backend", "env_type", "math_train_set", "math_val", "math_grader",
           "math_format_penalty", "template", "reasoning", "loss", "clip_high_threshold",
           "temperature", "max_tokens", "lora_rank", "lora_alpha", "learning_rate", "batch_size",
           "responses_per_prompt", "max_steps", "val_every", "val_samples_per_prompt",
           "val_temperature", "val_top_p", "save_weights_at_end")


def test_math_opd_grpo_entry_point_uses_the_math_env(monkeypatch):
    from training_sessions_cookbook.recipes.math_opd import train_grpo as recipe

    seen = {}
    monkeypatch.setattr(recipe, "run", lambda args: seen.update(env=args.env_type))
    monkeypatch.setattr(sys, "argv", ["train", "--base_model", "m"])
    recipe.main()
    assert seen == {"env": "math"}


def test_math_opd_opd_entry_point_uses_opd_on_the_math_env(monkeypatch):
    from training_sessions_cookbook.recipes.math_opd import train as recipe

    seen = {}
    monkeypatch.setattr(recipe, "distill_main", lambda method, envs=None: seen.update(method=method, envs=envs))
    recipe.main()
    assert seen == {"method": "opd", "envs": ("math",)}


def test_math_prompt_with_the_real_qwen_templates():
    """Qwen3.5 students and the Qwen3.6 teacher: same tokenizer, same math prompt, one-token </think>."""
    transformers = pytest.importorskip("transformers")
    from training_sessions_cookbook.distill.teacher import check_tokenizers_match
    from training_sessions_cookbook.rl.prompts import apply_hf

    try:
        teacher = transformers.AutoTokenizer.from_pretrained(_TEACHER, local_files_only=True)
        student = transformers.AutoTokenizer.from_pretrained(_STUDENTS["9b"], local_files_only=True)
    except Exception:
        pytest.skip("Qwen3.5-9B / Qwen3.6-27B tokenizers not cached locally")
    obs = cm.make_math_observation("What is 1 + 1?")
    assert check_tokenizers_match(student, teacher) is None
    on = apply_hf(obs, student, reasoning="auto")
    assert on == apply_hf(obs, teacher, reasoning="auto")
    assert student.decode(on).endswith("\\boxed{}.<|im_end|>\n<|im_start|>assistant\n<think>\n")
    assert student.decode(apply_hf(obs, student, reasoning="off")).endswith("<think>\n\n</think>\n\n")
    assert len(student.encode("</think>", add_special_tokens=False)) == 1
