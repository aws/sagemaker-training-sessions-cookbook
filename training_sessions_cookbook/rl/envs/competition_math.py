"""Competition-math environment: single-turn problems with a verifiable final answer.

Data (all read from local files, so training runs offline):

* train: Skywork-OR1-RL-Data's math split (``Skywork/Skywork-OR1-RL-Data``,
  LaTeX answers, its STILL-3 rows dropped: 102,077), deduplicated.
  ``--dataset_path`` replaces it with a local file, e.g. the output of
  ``tools/filter_by_pass_rate.py``.
* validation: AIME 2024 / 2025 / 2026 (``math-ai/aime24``, ``aime25``,
  ``aime26``; Apache-2.0), pooled by default (``--math_val
  aime24,aime25,aime26``: 89 problems, AIME 2026 I-1 excluded because it is
  verbatim in the training set). Each validation row carries ``val_group``
  (its year), so validation also reports ``val/accuracy/aime24`` etc.

``tools/download_math_data.py`` (run where there is internet) writes the
normalised files into the data directory: ``--math_data_dir``, else
``$MATH_DATA_DIR``, else ``~/.cache/math_data``. Each line is ``{"id",
"problem", "answer", "source", ...}``; :func:`env_row` maps it to the rollout
shape ``{"question", "answer", ...}``.

The prompt is the problem followed by Qwen's recommended instruction
(:data:`INSTRUCTION`); render it with the model's chat template
(``--template hf``; thinking per ``--reasoning``). Grading is
:mod:`.math_grader`: reward 1 for a correct final answer, 0 otherwise, and
``-math_format_penalty`` (default 0) when no answer can be extracted. With
``--truncation_reward r`` (default unset = off), a response the sampler cut at
``--max_tokens`` gets reward ``r`` instead of its grade, the math counterpart of
code_rl's ``--context_overflow_reward`` (e.g. ``-0.1``: running out of budget
is worse than a wrong answer). ``step_info`` carries ``passed`` (used by SDPO's
sibling selection), the parsed answer and ``truncated``; there is no textual
feedback.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
from typing import Iterable, Optional

from .math_grader import score_response

logger = logging.getLogger(__name__)

#: Appended to every problem (Qwen3.5 / Qwen3.6 model cards, competition math).
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

#: File names in the data directory (written by tools/download_math_data.py).
TRAIN_FILES = {"skywork": "skywork_or1_math.jsonl"}
VAL_FILES = {"aime24": "aime24.jsonl", "aime25": "aime25.jsonl", "aime26": "aime26.jsonl",
             # MATH-500 is EVAL-ONLY and not in DEFAULT_VAL: it is one of the five benchmarks in
             # the general-retention mean (with IFEval, AIME 24/25/26 and MMLU-Pro), used to see
             # whether distilling on one task's prompts costs capability elsewhere. Select it
             # explicitly with --math_val math500, or pool it, e.g. --math_val aime24,math500.
             "math500": "math500.jsonl"}
TRAIN_SETS = ("skywork",)
DEFAULT_VAL = "aime24,aime25,aime26"
#: Skywork-OR1 rows from this source have no declared licence; never trained on.
EXCLUDED_SOURCES = ("train-math-still3",)


def make_math_observation(problem: str) -> str:
    """The user observation for a problem (shared by the env, validation and the tools)."""
    return f"{problem.strip()}\n\n{INSTRUCTION}"


def problem_key(problem: str) -> str:
    """Lowercased alphanumerics of a problem: the (aggressive) evaluation-overlap key."""
    return re.sub(r"[^a-z0-9]+", "", str(problem).lower())


def dedupe_key(problem: str) -> str:
    """Lowercased problem with whitespace collapsed: the training-set duplicate key."""
    return " ".join(str(problem).lower().split())


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def math_data_dir(args=None) -> str:
    """``--math_data_dir``, else ``$MATH_DATA_DIR``, else ``~/.cache/math_data``."""
    explicit = getattr(args, "math_data_dir", None) if args is not None else None
    return explicit or os.getenv("MATH_DATA_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "math_data")


def read_rows(path: str) -> list[dict]:
    """Rows of a normalised JSONL (or Parquet) file."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"math data file {path} not found. Download it where there is internet with "
            "`python tools/download_math_data.py --output_dir <dir>`, copy the directory "
            "here and point $MATH_DATA_DIR (or --math_data_dir) at it.")
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq  # lazy

        return pq.read_table(path).to_pylist()
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def env_row(row: dict) -> dict:
    """A normalised row (``problem``) in the rollout shape (``question``, string ``answer``)."""
    question = row.get("question") or row.get("problem")
    if question is None or row.get("answer") is None:
        raise ValueError(f"math row without a problem/question or answer: {sorted(row)}")
    return {**row, "question": str(question), "answer": str(row["answer"]).strip()}


def load_train_rows(data_dir: str, train_set: str = "skywork", *, seed: int = 0,
                    max_prompts: Optional[int] = None) -> list[dict]:
    """Training rows: the selected set(s), deduplicated by problem, shuffled with ``seed``."""
    if train_set not in TRAIN_SETS:
        raise ValueError(f"unknown --math_train_set {train_set!r} (expected one of {TRAIN_SETS})")
    rows: list[dict] = []
    for name in train_set.split("+"):
        part = read_rows(os.path.join(data_dir, TRAIN_FILES[name]))
        part = [r for r in part if r.get("source") not in EXCLUDED_SOURCES]
        rows += part
    seen, unique = set(), []
    for row in rows:
        key = dedupe_key(row.get("problem") or row.get("question", ""))
        if key not in seen:
            seen.add(key)
            unique.append(env_row(row))
    random.Random(seed).shuffle(unique)
    if max_prompts is not None:
        unique = unique[:max_prompts]
    logger.info("Math training set %s: %d problems (%d before dedupe)",
                train_set, len(unique), len(rows))
    return unique


def parse_val_sets(text: Optional[str]) -> list[str]:
    """``"aime24,aime26"`` -> ``["aime24", "aime26"]``; ``"none"`` / empty -> ``[]``."""
    names = [n.strip() for n in str(text or "").split(",") if n.strip()]
    if names in ([], ["none"]):
        return []
    # A name ending in ".jsonl" is a custom file (absolute, or relative to the math data dir) in
    # the same {"problem", "answer"} format, e.g. a prompt set to sample teacher SFT traces on.
    unknown = [n for n in names if n not in VAL_FILES and not n.endswith(".jsonl")]
    if unknown:
        raise ValueError(f"unknown --math_val sets {unknown} (known: {sorted(VAL_FILES)}, "
                         "none, or a *.jsonl file)")
    return names


def load_val_rows(data_dir: str, sets: Iterable[str]) -> list[dict]:
    """Validation rows of ``sets`` in order, each tagged with ``val_group`` (its set name)."""
    rows = []
    for name in sets:
        for row in read_rows(os.path.join(data_dir, VAL_FILES.get(name, name))):
            rows.append({**env_row(row), "val_group": name})
    return rows


def train_rows_from_args(args, dataset=None) -> list[dict]:
    """The training rows for ``args``: ``dataset`` (``--dataset_path``) or the data directory."""
    from ..config import cfg

    if cfg(args, "dataset_path") and dataset is not None:
        rows = [env_row(r) for r in dataset]
        logger.info("Math training set from %s: %d problems", cfg(args, "dataset_path"), len(rows))
        return rows
    return load_train_rows(math_data_dir(args), args.math_train_set, seed=cfg(args, "seed"),
                           max_prompts=cfg(args, "max_prompts"))


def val_rows_from_args(args) -> Optional[list[dict]]:
    """Validation rows for ``--math_val`` (``None`` when ``none``)."""
    sets = parse_val_sets(getattr(args, "math_val", DEFAULT_VAL))
    return load_val_rows(math_data_dir(args), sets) if sets else None


def math_val_score(row, response_text: str, args) -> float:
    """Validation hook (registry ``val_score``): 1.0 when the final answer is correct."""
    grader = getattr(args, "math_grader", None) or "auto"
    reward, info = score_response(response_text, row["answer"], grader=grader)
    return 1.0 if info["passed"] else 0.0


# ---------------------------------------------------------------------------
# Env
# ---------------------------------------------------------------------------


class MathEnv:
    """Single-turn math env: one answer per episode, reward 1/0 (``-format_penalty`` unparsable).

    ``assign_problem(question, answer)`` sets the next problem (the rollout loop
    passes the row's ``question`` / ``answer``); ``reset`` returns the problem
    plus :data:`INSTRUCTION`; ``step`` grades the response and ends the episode.

    ``truncation_reward`` (``None`` = off): the reward of a response the sampler
    cut at the token budget, replacing its grade whatever it is (a truncated
    response did not finish, even if a ``\\boxed`` answer is in it). The env
    only sees text, so the rollout loop reports truncation through
    :meth:`note_truncated` (from the sampler's ``stop_reason``) before ``step``.
    """

    env_type = "math"

    def __init__(self, dataset: Optional[list] = None, *, grader: str = "auto",
                 format_penalty: float = 0.0, truncation_reward: Optional[float] = None):
        self.dataset = dataset or []
        self.grader = grader
        self.format_penalty = format_penalty
        self.truncation_reward = None if truncation_reward is None else float(truncation_reward)
        self._truncated = False
        self._assigned: Optional[tuple] = None
        self._pos = 0
        self.question: Optional[str] = None
        self.answer: Optional[str] = None

    def assign_problem(self, question: str, answer: str) -> None:
        self._assigned = (question, answer)

    def reset(self, seed: Optional[int] = None) -> tuple:
        if self._assigned is not None:
            self.question, self.answer = self._assigned
            self._assigned = None
        elif self.dataset:
            row = self.dataset[self._pos % len(self.dataset)]
            self._pos += 1
            self.question, self.answer = row["question"], row["answer"]
        else:
            raise RuntimeError("MathEnv.reset(): no problem assigned and no dataset")
        self._truncated = False
        return make_math_observation(self.question), {"env_type": self.env_type}

    def grade(self, response: str) -> tuple[float, dict]:
        """``(reward, info)`` for a response to the current problem."""
        return score_response(response, str(self.answer or ""), grader=self.grader,
                              format_penalty=self.format_penalty)

    def note_truncated(self, truncated: bool) -> None:
        """Mark the response about to be graded as cut at the token budget (or not)."""
        self._truncated = bool(truncated)

    def step(self, action: str) -> tuple:
        reward, info = self.grade(action)
        info["env_type"] = self.env_type
        info["truncated"] = self._truncated
        if self._truncated and self.truncation_reward is not None:
            info["graded_reward"] = reward
            reward = self.truncation_reward
        self._truncated = False
        return "", reward, True, True, info
