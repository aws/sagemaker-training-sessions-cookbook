#!/usr/bin/env python3
"""Download and normalise the competition-math data the ``math`` env reads offline.

Copy ``--output_dir`` to the machine that runs training and point
``$MATH_DATA_DIR`` (or ``--math_data_dir``) at it. Every file is JSONL with
one problem per line, ``{"id", "problem", "answer", "source", ...}``:

==========================  ===============================================  =========
file                        source                                           rows
==========================  ===============================================  =========
``skywork_or1_math.jsonl``  ``Skywork/Skywork-OR1-RL-Data`` split ``math``,  102,077
                            ``train-math-still3`` rows dropped
``aime24.jsonl``            ``math-ai/aime24`` (answer = the solution's      30
                            ``\\boxed{}``)
``aime25.jsonl``            ``math-ai/aime25``                               30
``aime26.jsonl``            ``math-ai/aime26`` minus problem I-1             29
==========================  ===============================================  =========

Cleaning:

* AIME 2026 I-1 ("Patrick started walking ...", answer 277) is in the training
  set verbatim, so it is excluded from ``aime26.jsonl``; any training problem
  that equals an AIME 2024-2026 problem (lowercased alphanumerics) is dropped
  from the training files.
* Skywork's ``ground_truth`` (a JSON list of one LaTeX string) becomes
  ``answer``; ``--skip_skywork`` skips this set (its licence is under review).

``manifest.json`` records the dataset revisions, row counts, the dropped
problems and each file's sha256.

Usage::

    python tools/download_math_data.py --output_dir /path/to/math_data
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training_sessions_cookbook.rl.envs.competition_math import (  # noqa: E402
    EXCLUDED_SOURCES,
    TRAIN_FILES,
    VAL_FILES,
    math_data_dir,
    problem_key,
)
from training_sessions_cookbook.rl.envs.math_grader import last_boxed  # noqa: E402

logger = logging.getLogger("download_math_data")

SKYWORK = ("Skywork/Skywork-OR1-RL-Data", "data/math-00000-of-00001.parquet")
AIME = {
    "aime24": ("math-ai/aime24", "test-00000-of-00001.parquet"),
    "aime25": ("math-ai/aime25", "test.jsonl"),
    "aime26": ("math-ai/aime26", "aime2026.jsonl"),
}
#: MATH-500 (MIT): the 500-problem test split of Hendrycks MATH used by Lightman et al. Eval only,
#: and it goes through the SAME eval_keys decontamination as AIME - MATH problems are common in
#: RL math corpora, so training rows that duplicate one must be dropped or retention numbers are
#: measuring memorisation.
MATH500 = ("HuggingFaceH4/MATH-500", "test.jsonl")
#: (set, problem prefix, answer) of evaluation problems excluded as training duplicates.
EXCLUDED_EVAL = (("aime26", "Patrick started walking", "277"),)


def _download(repo: str, filename: str, cache_dir: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type="dataset", local_dir=cache_dir)


def _revision(repo: str) -> Optional[str]:
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(repo).sha
    except Exception as exc:  # informational only
        logger.warning("could not read the revision of %s: %r", repo, exc)
        return None


def _read(path: str) -> list[dict]:
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _answer_str(value) -> str:
    text = str(value).strip()
    return str(int(text)) if text.lstrip("-").isdigit() else text


def _first_user_content(messages) -> str:
    return next(m["content"] for m in messages if m.get("role") == "user")


def normalize_skywork(raw_rows: list[dict]) -> tuple[list, int]:
    """``(rows, n_excluded_source)``: the math split with its answer list unwrapped."""
    rows, excluded = [], 0
    for r in raw_rows:
        if r["data_source"] in EXCLUDED_SOURCES:
            excluded += 1
            continue
        answers = json.loads(r["reward_model"]["ground_truth"])
        if isinstance(answers, str):
            answers = [answers]
        item = {
            "id": f"skywork-{r['extra_info']['index']}",
            "problem": _first_user_content(r["prompt"]).strip(),
            "answer": str(answers[0]).strip(),
            "source": r["data_source"],
            "model_difficulty": (r.get("extra_info") or {}).get("model_difficulty"),
        }
        if len(answers) > 1:
            item["answers"] = [str(a) for a in answers]
        rows.append(item)
    return rows, excluded


def normalize_aime(name: str, raw_rows: list[dict]) -> tuple[list, list]:
    """``(rows, excluded)`` of one AIME year (answers as canonical integer strings)."""
    rows, excluded = [], []
    for r in raw_rows:
        answer = r.get("answer")
        if answer is None:  # math-ai/aime24 keeps it in the solution
            answer = last_boxed(r.get("solution", ""))
        if answer is None:
            raise ValueError(f"{name} problem {r.get('id')}: no answer")
        item = {"id": f"{name}-{r.get('id')}", "problem": str(r["problem"]).strip(),
                "answer": _answer_str(answer), "source": name}
        if r.get("url"):
            item["url"] = r["url"]
        if any(name == s and item["problem"].startswith(p) and item["answer"] == a
               for s, p, a in EXCLUDED_EVAL):
            excluded.append(item)
            continue
        rows.append(item)
    return rows, excluded


def normalize_math500(raw_rows: list[dict]) -> list[dict]:
    """MATH-500 rows in our schema. ``answer`` is given directly; fall back to the boxed solution."""
    rows = []
    for i, r in enumerate(raw_rows):
        answer = r.get("answer")
        if answer is None or str(answer).strip() == "":
            answer = last_boxed(r.get("solution", ""))
        if answer is None:
            raise ValueError(f"math500 problem {r.get('unique_id', i)}: no answer")
        item = {"id": f"math500-{r.get('unique_id', i)}", "problem": str(r["problem"]).strip(),
                "answer": _answer_str(answer), "source": "math500"}
        for k in ("subject", "level"):
            if r.get(k) is not None:
                item[k] = r[k]
        rows.append(item)
    return rows


def drop_eval_duplicates(rows: list[dict], eval_keys: dict) -> tuple[list, list]:
    """``(kept, dropped)``: training rows whose problem equals an evaluation problem dropped."""
    kept, dropped = [], []
    for r in rows:
        hit = eval_keys.get(problem_key(r["problem"]))
        if hit:
            dropped.append({"id": r["id"], "reason": f"equals evaluation problem {hit}",
                            "problem": r["problem"][:120]})
        else:
            kept.append(r)
    return kept, dropped


def _write(rows: list[dict], path: str) -> dict:
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    logger.info("wrote %d rows to %s", len(rows), path)
    return {"rows": len(rows), "sha256": digest}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output_dir", default=None,
                   help="Where to write the files (default: $MATH_DATA_DIR, else ~/.cache/math_data).")
    p.add_argument("--hf_cache_dir", default=None,
                   help="Where the raw downloads go (default: {output_dir}/_raw).")
    p.add_argument("--skip_skywork", action="store_true", help="Do not build the Skywork file.")
    p.add_argument("--skip_math500", action="store_true",
                   help="Do not build math500.jsonl (eval-only, part of the retention mean).")
    return p


def main(argv=None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    opts = build_parser().parse_args(argv)
    out = opts.output_dir or math_data_dir()
    raw = opts.hf_cache_dir or os.path.join(out, "_raw")
    os.makedirs(out, exist_ok=True)
    manifest: dict = {"files": {}, "revisions": {}, "dropped": {}}

    eval_keys, excluded_eval = {}, []
    for name, (repo, filename) in AIME.items():
        rows, excluded = normalize_aime(name, _read(_download(repo, filename, raw)))
        excluded_eval += excluded
        for r in rows + excluded:
            eval_keys[problem_key(r["problem"])] = r["id"]
        manifest["files"][VAL_FILES[name]] = _write(rows, os.path.join(out, VAL_FILES[name]))
        manifest["revisions"][repo] = _revision(repo)
    if not opts.skip_math500:
        m5 = normalize_math500(_read(_download(*MATH500, raw)))
        for r in m5:
            eval_keys[problem_key(r["problem"])] = r["id"]
        manifest["files"][VAL_FILES["math500"]] = _write(
            m5, os.path.join(out, VAL_FILES["math500"]))
        manifest["revisions"][MATH500[0]] = _revision(MATH500[0])
        logger.info("math500: %d problems", len(m5))
    manifest["dropped"]["eval_excluded"] = [
        {"id": r["id"], "answer": r["answer"], "problem": r["problem"][:120]} for r in excluded_eval]

    if not opts.skip_skywork:
        sky_rows, n_still = normalize_skywork(_read(_download(*SKYWORK, raw)))
        sky_rows, dup = drop_eval_duplicates(sky_rows, eval_keys)
        manifest["files"][TRAIN_FILES["skywork"]] = _write(
            sky_rows, os.path.join(out, TRAIN_FILES["skywork"]))
        manifest["files"][TRAIN_FILES["skywork"]]["by_source"] = dict(
            collections.Counter(r["source"] for r in sky_rows))
        manifest["dropped"]["skywork"] = dup
        manifest["dropped"]["skywork_excluded_sources"] = {s: n_still for s in EXCLUDED_SOURCES}
        manifest["revisions"][SKYWORK[0]] = _revision(SKYWORK[0])

    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    logger.info("manifest: %s", json.dumps({k: v["rows"] for k, v in manifest["files"].items()}))
    return manifest


if __name__ == "__main__":
    main()
