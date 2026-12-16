"""Instruction-following (IF) environment and IFEval evaluation.

Training prompts: ``allenai/IF_multi_constraints_upto5`` (IFTrain, ODC-BY; 95,373
prompts with 1-5 verifiable constraints each, stored as ``messages`` plus a
``ground_truth`` string of ``[{"instruction_id": [...], "kwargs": [...]}]``).
Only rows whose constraints are all IFEval instruction types (the 25 that
:mod:`.ifeval_checks` verifies) are kept by default: 18,221 rows (19.1%); the
other IFTrain types (IFBench-style ``last_word:*``, ``count:*``, ...) have no
checker here. ``--ifeval_constraints any`` keeps every row with at least one
supported constraint and scores only those.

Evaluation: ``google/IFEval`` (Apache-2.0, 541 prompts), reported the standard
way: prompt-level and instruction-level accuracy, each strict and loose
(:func:`aggregate_ifeval`, :func:`ifeval_report`). In-loop validation
(``--ifeval_val ifeval``) goes through the registry's ``val_dataset_builder`` /
``val_score`` hooks and logs prompt-level strict accuracy as ``val/accuracy``.

Reward (``--ifeval_reward``): ``strict`` = 1.0 when every constraint is
satisfied, else 0.0; ``fraction`` = the fraction satisfied. Each step's info
carries ``passed`` and ``feedback`` (the violated constraints, each with its
measured value), also mirrored at ``metrics["feedback"]`` where SDPO's
feedback reader (:func:`distill.context.sandbox_feedback`) looks.

Rows are normalized to the env shape the rollout loop hands to
``assign_problem(question, answer)``: ``{"id", "question", "answer"}`` with
``answer = {"instruction_id_list": [...], "kwargs": [...]}`` (the grading spec,
the analogue of GSM8K's answer). Stdlib only; ``datasets`` is imported lazily
by the HF loaders, ``langdetect`` by the language checkers.
"""

from __future__ import annotations

import collections
import logging
import random
import re
from typing import Any, Iterable, Optional

from .ifeval_checks import (
    LANGDETECT_INSTRUCTIONS,
    SUPPORTED_INSTRUCTIONS,
    check,
    check_loose,
    instructions_of,
    langdetect_available,
    tokenizer_backend,
)

logger = logging.getLogger(__name__)

IF_TRAIN_DATASET = "allenai/IF_multi_constraints_upto5"
IFEVAL_DATASET = "google/IFEval"

REWARD_MODES = ("strict", "fraction")
CONSTRAINT_FILTERS = ("all", "any")


# ---------------------------------------------------------------------------
# Response text
# ---------------------------------------------------------------------------

_HARMONY_FINAL = "<|channel|>final<|message|>"
_TRAILING_SPECIAL = re.compile(
    r"(?:<\|return\|>|<\|end\|>|<\|im_end\|>|<end_of_turn>|<eos>|<\|endoftext\|>"
    r"|<\|eot_id\|>|</s>)\s*$"
)


def response_text(raw: str) -> str:
    """The user-visible answer in a decoded completion.

    Instructions constrain the answer, not the reasoning: drops a gpt-oss
    (harmony) analysis channel (keeping the ``final`` channel) or a
    ``<think>...</think>`` block, and trailing end-of-turn tokens. A completion
    that never left its reasoning (truncated) has no answer and yields ``""``.
    """
    text = raw or ""
    if "<|channel|>" in text:
        text = text.rsplit(_HARMONY_FINAL, 1)[1] if _HARMONY_FINAL in text else ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif text.lstrip().startswith("<think>"):
        text = ""
    while True:
        stripped = _TRAILING_SPECIAL.sub("", text)
        if stripped == text:
            break
        text = stripped
    return text.strip()


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def _prompt_text(row: dict) -> str:
    if row.get("question") is not None:
        return str(row["question"])
    if row.get("prompt") is not None:
        return str(row["prompt"])
    messages = row.get("messages") or []
    users = [m.get("content", "") for m in messages if m.get("role") == "user"]
    if not users:
        raise ValueError("row has no prompt / question / user message")
    return str(users[-1])


def normalize_row(row: dict) -> dict:
    """An IFEval / IFTrain / env row as ``{"id", "question", "answer"}`` (see module docstring)."""
    pairs = instructions_of(row)
    return {
        "id": str(row.get("id") or row.get("key") or ""),
        "question": _prompt_text(row),
        "answer": {
            "instruction_id_list": [iid for iid, _ in pairs],
            "kwargs": [kw for _, kw in pairs],
        },
    }


def _restrict(row: dict, keep: Iterable[bool]) -> dict:
    keep = list(keep)
    spec = row["answer"]
    return {**row, "answer": {
        "instruction_id_list": [i for i, k in zip(spec["instruction_id_list"], keep) if k],
        "kwargs": [kw for kw, k in zip(spec["kwargs"], keep) if k],
    }}


def _valid(row: dict) -> bool:
    """Whether every constraint's kwargs are well formed (checked on a dummy response)."""
    try:
        check(row, "x")
    except ValueError:
        return False
    return True


def prepare_rows(rows: Iterable[dict], *, constraint_filter: str = "all",
                 allow_langdetect: Optional[bool] = None) -> tuple[list[dict], dict]:
    """Normalize and filter rows to the constraints this module can check.

    ``constraint_filter="all"`` keeps rows whose constraints are all supported;
    ``"any"`` keeps rows with at least one, dropping the unsupported ones from
    the grading spec. When langdetect is unavailable (``allow_langdetect``
    defaults to whether it imports), its three instruction types count as
    unsupported. Returns ``(rows, stats)``; ``stats`` reports row and
    instruction coverage.
    """
    if constraint_filter not in CONSTRAINT_FILTERS:
        raise ValueError(f"constraint_filter must be one of {CONSTRAINT_FILTERS}")
    if allow_langdetect is None:
        allow_langdetect = langdetect_available()
    supported = SUPPORTED_INSTRUCTIONS if allow_langdetect else (
        SUPPORTED_INSTRUCTIONS - LANGDETECT_INSTRUCTIONS)
    stats = collections.Counter()
    unsupported = collections.Counter()
    out = []
    for raw in rows:
        stats["rows_in"] += 1
        try:
            row = normalize_row(raw)
        except (ValueError, SyntaxError, TypeError, KeyError):
            stats["rows_malformed"] += 1
            continue
        ids = row["answer"]["instruction_id_list"]
        keep = [i in supported for i in ids]
        stats["instructions_in"] += len(ids)
        for i, k in zip(ids, keep):
            if not k:
                unsupported[i] += 1
        if not any(keep) or (constraint_filter == "all" and not all(keep)):
            continue
        if not all(keep):
            row = _restrict(row, keep)
        if not _valid(row):
            stats["rows_bad_kwargs"] += 1
            continue
        stats["rows_kept"] += 1
        stats["instructions_kept"] += len(row["answer"]["instruction_id_list"])
        out.append(row)
    report = dict(stats)
    report["row_coverage"] = stats["rows_kept"] / max(1, stats["rows_in"])
    report["instruction_coverage"] = stats["instructions_kept"] / max(1, stats["instructions_in"])
    report["unsupported_top"] = dict(unsupported.most_common(10))
    return out, report


def _load_hf_rows(name: str, split: str = "train") -> list[dict]:
    try:
        import datasets
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("loading IF datasets needs `datasets`: pip install -e '.[ifeval]'") from exc
    return list(datasets.load_dataset(name, split=split))


def load_if_train_rows(rows: Optional[list] = None, *, dataset: str = IF_TRAIN_DATASET,
                       seed: int = 0, max_prompts: Optional[int] = None,
                       constraint_filter: str = "all") -> list[dict]:
    """IF training prompts: ``rows`` (a loaded file) or the HF ``dataset``, filtered and shuffled."""
    source = rows if rows is not None else _load_hf_rows(dataset)
    out, report = prepare_rows(source, constraint_filter=constraint_filter)
    logger.info("ifeval train set: kept %d of %d rows (%.1f%%), %.1f%% of instructions; "
                "most common unsupported: %s", report.get("rows_kept", 0),
                report.get("rows_in", 0), 100 * report["row_coverage"],
                100 * report["instruction_coverage"], report["unsupported_top"])
    if not out:
        raise ValueError("no instruction-following rows with supported constraints")
    random.Random(seed).shuffle(out)
    return out[:max_prompts] if max_prompts is not None else out


def load_ifeval_rows(rows: Optional[list] = None, *, max_prompts: Optional[int] = None) -> list[dict]:
    """IFEval prompts: ``rows`` (e.g. the reference ``input_data.jsonl``) or ``google/IFEval``.

    Every row is kept (IFEval is scored on all 541 prompts), so the language
    checks require ``langdetect``.
    """
    if not langdetect_available():
        raise ImportError("IFEval scoring needs langdetect: pip install langdetect")
    source = rows if rows is not None else _load_hf_rows(IFEVAL_DATASET)
    out = [normalize_row(r) for r in source]
    unsupported = {i for r in out for i in r["answer"]["instruction_id_list"]} - SUPPORTED_INSTRUCTIONS
    if unsupported:
        raise ValueError(f"IFEval rows use unsupported instructions: {sorted(unsupported)}")
    return out[:max_prompts] if max_prompts is not None else out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def feedback_text(results) -> Optional[str]:
    """The violated constraints as a bulleted list, or ``None`` when all were followed."""
    failed = [msg or f"Instruction {iid} was not followed." for iid, ok, msg in results if not ok]
    if not failed:
        return None
    lines = "\n".join(f"- {m}" for m in failed)
    return f"The response violated {len(failed)} of {len(results)} instructions:\n{lines}"


def score_response(row: dict, text: str, mode: str = "strict"):
    """``(reward, passed, results)`` for answer ``text`` (strict checks)."""
    if mode not in REWARD_MODES:
        raise ValueError(f"reward mode must be one of {REWARD_MODES}")
    results = check(row, text)
    n_ok = sum(ok for _, ok, _ in results)
    passed = n_ok == len(results)
    if mode == "strict":
        reward = 1.0 if passed else 0.0
    else:
        reward = n_ok / len(results) if results else 0.0
    return reward, passed, results


class IFEvalEnv:
    """Single-turn instruction-following env: one response, checked against every constraint.

    ``truncation_reward`` (``None`` = off, the same knob math has): the reward of a response the
    sampler cut at the token budget, replacing its grade whatever that grade is. It exists to
    penalise non-termination. With thinking on, Qwen3.5-9B never produced an answer on 19.5% of
    IFEval prompts - the same rate at a 16K and a 64K budget, so the model is looping, not running
    out of room - and because the grade is computed on whatever text came back, a response that
    loops forever and is then cut can still satisfy every constraint it happens to mention and
    score 1.0. GRPO on the raw grade therefore has no gradient against looping: it took the rate
    from 19.6% to only 13.6% while the score regressed. Setting this makes the loss of the episode
    the price of not finishing.

    The env only sees text, so the rollout loop reports truncation through :meth:`note_truncated`
    (from the sampler's ``stop_reason``) before ``step``.
    """

    def __init__(self, dataset: Optional[list] = None, reward_mode: str = "strict",
                 seed: int = 0, truncation_reward: Optional[float] = None) -> None:
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        self.dataset = dataset or []
        self.reward_mode = reward_mode
        self.truncation_reward = None if truncation_reward is None else float(truncation_reward)
        self.rng = random.Random(seed)
        self.row: Optional[dict] = None
        self._assigned: Optional[dict] = None
        self._truncated = False
        self.turns = 0

    def note_truncated(self, truncated: bool) -> None:
        """Mark the response about to be graded as cut at the token budget (or not)."""
        self._truncated = bool(truncated)

    def assign_problem(self, question: str, answer: Any) -> None:
        """Pre-assign the prompt and its grading spec (``row["answer"]``) for the next ``reset()``."""
        self._assigned = {"question": question, "answer": answer}

    def reset(self, seed: Optional[int] = None) -> tuple[str, dict]:
        if seed is not None:
            self.rng = random.Random(seed)
        if self._assigned is not None:
            self.row, self._assigned = self._assigned, None
        elif self.dataset:
            self.row = self.rng.choice(self.dataset)
        else:
            raise RuntimeError("IFEvalEnv.reset() with no assigned problem and no dataset")
        self.turns = 0
        return self.row["question"], {"env_type": "ifeval"}

    def step(self, action: str) -> tuple[str, float, bool, bool, dict]:
        if self.row is None:
            raise RuntimeError("step() called before reset()")
        self.turns += 1
        reward, passed, results = score_response(self.row, response_text(action), self.reward_mode)
        feedback = "" if passed else (feedback_text(results) or "")
        n_ok = sum(ok for _, ok, _ in results)
        info = {
            "env_type": "ifeval",
            "passed": passed,
            "feedback": feedback,
            "results": [{"instruction_id": i, "ok": ok, "message": m} for i, ok, m in results],
            "metrics": {
                "feedback": feedback,
                "frac_followed": n_ok / len(results) if results else 0.0,
                "num_instructions": float(len(results)),
            },
        }
        info["truncated"] = self._truncated
        if self._truncated and self.truncation_reward is not None:
            info["graded_reward"] = float(reward)
            reward = self.truncation_reward
            info["passed"] = False
        self._truncated = False
        return "", float(reward), True, True, info


# ---------------------------------------------------------------------------
# IFEval metrics
# ---------------------------------------------------------------------------


def ifeval_val_reward(row: dict, response: str, args=None) -> float:
    """The registry ``val_score``: prompt-level strict accuracy (0/1) of a raw completion.

    ``val/accuracy`` is then IFEval's headline number. The other three
    accuracies come from :func:`ifeval_report` (``tools/eval_ifeval.py``, which
    can also re-score a run's ``validation_examples.jsonl``).
    """
    del args
    return 1.0 if all(ok for _, ok, _ in check(row, response_text(response))) else 0.0


def ifeval_val_score(row: dict, response: str) -> dict:
    """Per-prompt IFEval scores of a raw completion: prompt-level and instruction counts.

    ``reward`` is prompt-level strict accuracy (0/1); aggregate a list of these
    with :func:`aggregate_ifeval`.
    """
    text = response_text(response)
    strict = check(row, text)
    loose = check_loose(row, text)
    strict_ok = [ok for _, ok, _ in strict]
    loose_ok = [ok for _, ok, _ in loose]
    return {
        "reward": float(all(strict_ok)),
        "prompt_strict": float(all(strict_ok)),
        "prompt_loose": float(all(loose_ok)),
        "inst_strict_followed": float(sum(strict_ok)),
        "inst_loose_followed": float(sum(loose_ok)),
        "inst_total": float(len(strict_ok)),
    }


def aggregate_ifeval(scores: list[dict]) -> dict:
    """The four standard IFEval accuracies over :func:`ifeval_val_score` outputs.

    Prompt-level = fraction of prompts with every instruction followed;
    instruction-level = followed instructions / all instructions (a micro
    average, as in the reference ``print_report``).
    """
    n = len(scores)
    total = sum(s["inst_total"] for s in scores)
    return {
        "ifeval_prompt_strict": sum(s["prompt_strict"] for s in scores) / n if n else 0.0,
        "ifeval_prompt_loose": sum(s["prompt_loose"] for s in scores) / n if n else 0.0,
        "ifeval_inst_strict": sum(s["inst_strict_followed"] for s in scores) / total if total else 0.0,
        "ifeval_inst_loose": sum(s["inst_loose_followed"] for s in scores) / total if total else 0.0,
    }


def ifeval_report(rows: list[dict], responses: list[str]) -> dict:
    """Full IFEval report: the four accuracies plus per-category and per-instruction accuracy.

    ``responses`` are raw completions aligned with ``rows``. Returns
    ``{"num_prompts", "tokenizer_backend", "prompt_strict", "prompt_loose",
    "inst_strict", "inst_loose", "by_category", "by_instruction"}`` where the
    breakdowns map ``id -> {"strict", "loose", "count"}``.
    """
    if len(rows) != len(responses):
        raise ValueError("rows and responses differ in length")
    scores = []
    tiers = {"by_category": collections.defaultdict(lambda: [0, 0, 0]),
             "by_instruction": collections.defaultdict(lambda: [0, 0, 0])}
    for row, response in zip(rows, responses):
        scores.append(ifeval_val_score(row, response))
        text = response_text(response)
        for (iid, s_ok, _), (_, l_ok, _) in zip(check(row, text), check_loose(row, text)):
            for key, name in (("by_category", iid.split(":")[0]), ("by_instruction", iid)):
                acc = tiers[key][name]
                acc[0] += s_ok
                acc[1] += l_ok
                acc[2] += 1
    agg = aggregate_ifeval(scores)
    report = {
        "num_prompts": len(rows),
        "tokenizer_backend": tokenizer_backend(),
        "prompt_strict": agg["ifeval_prompt_strict"],
        "prompt_loose": agg["ifeval_prompt_loose"],
        "inst_strict": agg["ifeval_inst_strict"],
        "inst_loose": agg["ifeval_inst_loose"],
    }
    for key, table in tiers.items():
        report[key] = {name: {"strict": s / c, "loose": lo / c, "count": c}
                       for name, (s, lo, c) in sorted(table.items())}
    return report


# ---------------------------------------------------------------------------
# Registry entry points
# ---------------------------------------------------------------------------


def build_ifeval_env_factory(args):
    """``--env_type ifeval`` factory builder: load the IF prompts and publish them.

    With ``--dataset_path`` the rows already loaded from that file (IFTrain,
    IFEval or env shape) are used; otherwise ``--ifeval_train_dataset`` is
    downloaded. The filtered, shuffled rows replace the shared dataset, so the
    central sampler iterates them (as ``code_rl`` does with its tasks).
    """
    from ..config import cfg
    from ..runstate import set_shared_dataset, shared_dataset

    file_rows = shared_dataset(args) if cfg(args, "dataset_path") else None
    rows = load_if_train_rows(
        file_rows,
        dataset=cfg(args, "ifeval_train_dataset"),
        seed=cfg(args, "seed"),
        max_prompts=cfg(args, "max_prompts"),
        constraint_filter=cfg(args, "ifeval_constraints"),
    )
    set_shared_dataset(args, rows)
    reward_mode = cfg(args, "ifeval_reward")
    trunc = cfg(args, "truncation_reward")
    return lambda: IFEvalEnv(dataset=rows, reward_mode=reward_mode, seed=cfg(args, "seed"),
                             truncation_reward=trunc)


def build_ifeval_val_dataset(args) -> Optional[list]:
    """The registry ``val_dataset_builder``: google/IFEval rows for ``--ifeval_val ifeval``.

    Used when ``--val_dataset_path`` is unset (a file passed there must be in
    the env row shape, e.g. the output of :func:`normalize_row`); the loop caps
    it with ``--val_max_prompts``.
    """
    from ..config import cfg

    if cfg(args, "ifeval_val") == "ifeval":
        return load_ifeval_rows()
    return None
