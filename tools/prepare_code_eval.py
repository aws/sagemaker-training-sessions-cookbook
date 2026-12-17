#!/usr/bin/env python3
"""Build a HELD-OUT OpenCodeInstruct eval set, disjoint from the domain-SFT set.

Why this exists: the damage is installed by SFT on ``nvidia/OpenCodeInstruct``
(``tools/prepare_code_sft.py``), and the OPD and GRPO arms then recover instruction-following on
unrelated prompts. The open question is what that recovery costs the coding
ability the SFT stage deliberately gained. Measuring it needs code prompts the student has
never been trained on, graded by execution rather than by text overlap.

**Disjointness is enforced by construction, not by assumption.** This streams the
same dataset in the same order and applies ``prepare_code_sft.to_conversation``
-- the training selector itself, imported, not re-implemented -- to count the
rows training consumed, then skips exactly that many *passing* rows before
collecting any. Re-implementing the predicate would silently overlap the moment
either filter changed; ``--skip`` must match the SFT run's ``--max_rows``.
The row count alone is still not sufficient, because the dataset repeats
prompts across the skip boundary, so the skip phase also records the prompt
strings it consumed and the keep phase rejects any candidate matching one
(see :func:`build`).

``unit_tests`` ships with the dataset as a JSON list of ``assert`` strings, and
``tests_execution_status`` records which passed for the dataset's own reference
solution. Only rows whose reference passes EVERY test are kept (the same
``average_test_score == 1.0`` bar training used), so a failure at eval time is
the student's, not a broken test.

Output rows carry the keys the cookbook's ``code_rl`` validation path reads
(``prompt`` / ``test_code`` / ``reference_solution``) plus the raw
``unit_tests`` list and ``id``, so the same file works with
``tools/eval_code_retention.py`` and with ``--val_dataset_path``.

NOTE on ``--val_dataset_path``: the in-loop grader (``validation.py
_evaluate_code``) concatenates the RAW response with ``test_code``, so a
markdown-fenced answer scores 0 there. ``tools/eval_code_retention.py``
extracts the fenced block first and is the intended consumer.

    python tools/prepare_code_eval.py                    # -> data/opencodeinstruct_eval.jsonl
    python tools/prepare_code_eval.py --max_rows 1000 --skip 20000
"""

from __future__ import annotations

import argparse
import json
import os
import sys

DATASET = "nvidia/OpenCodeInstruct"


def _training_selector():
    """``prepare_code_sft.to_conversation``, imported so the filter cannot drift."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from prepare_code_sft import to_conversation
    return to_conversation


def unit_tests_of(row: dict) -> list[str]:
    """The row's asserts as a list of strings (``[]`` when absent or malformed)."""
    raw = row.get("unit_tests")
    if not raw:
        return []
    if isinstance(raw, list):
        tests = raw
    else:
        try:
            tests = json.loads(raw)
        except (TypeError, ValueError):
            return []
    return [t for t in (str(x).strip() for x in tests) if t]


def reference_passes_all(row: dict) -> bool:
    """Every recorded test verdict is ``pass`` (and there is at least one)."""
    raw = row.get("tests_execution_status")
    if not raw:
        return False
    try:
        status = raw if isinstance(raw, list) else json.loads(raw)
    except (TypeError, ValueError):
        return False
    return bool(status) and all(str(s).lower() == "pass" for s in status)


def to_eval_row(row: dict, group: str) -> dict | None:
    tests = unit_tests_of(row)
    prompt = (row.get("input") or "").strip()
    if not tests or not prompt or not reference_passes_all(row):
        return None
    return {
        "id": row.get("id"),
        "prompt": prompt,
        "test_code": "\n".join(tests),
        "unit_tests": tests,
        "reference_solution": (row.get("output") or "").strip(),
        "val_group": group,
    }


def build(stream, skip: int, max_rows: int, min_test_score: float, group: str):
    """Yield eval rows from AFTER the first ``skip`` training-selected rows.

    Disjointness is enforced on two axes, because the row count alone is not
    enough: OpenCodeInstruct repeats prompts (45 distinct prompts occur more
    than once inside the first 20,000 training-selected rows), so a prompt can
    sit on BOTH sides of the skip boundary and leak into the holdout even
    though the positional arithmetic is exact. Measured before this guard
    existed: 1 of 500 eval prompts was already in the SFT set.

    So the skip phase records every training-selected prompt string, and the
    keep phase rejects any candidate whose prompt was seen there. Emitted
    prompts are also deduplicated against each other - a repeated eval prompt
    would weight one problem twice in the average.
    """
    to_conversation = _training_selector()
    consumed = kept = 0
    skipped_unusable = 0
    train_prompts: set[str] = set()
    emitted: set[str] = set()
    leaked = repeated = 0
    for row in stream:
        if consumed < skip:
            # Count with the TRAINING predicate, so "skip 20000" means the same
            # 20000 rows the SFT file contains - not the first 20000 of the stream.
            if to_conversation(row, min_test_score) is not None:
                consumed += 1
                train_prompts.add((row.get("input") or "").strip())
            continue
        if kept >= max_rows:
            break
        if to_conversation(row, min_test_score) is None:
            continue          # would not have been trainable either; not a holdout candidate
        out = to_eval_row(row, group)
        if out is None:
            skipped_unusable += 1
            continue
        if out["prompt"] in train_prompts:
            leaked += 1       # same prompt earlier in the stream: the student trained on it
            continue
        if out["prompt"] in emitted:
            repeated += 1
            continue
        emitted.add(out["prompt"])
        kept += 1
        yield out
    if consumed < skip:
        raise SystemExit(
            f"dataset exhausted after {consumed} training-selected rows, fewer than "
            f"--skip {skip}: the holdout would OVERLAP the SFT set. Lower --skip to "
            f"the SFT run's actual --max_rows."
        )
    print(f"skipped {consumed} training-selected rows "
          f"({len(train_prompts)} distinct prompts); "
          f"{skipped_unusable} candidates dropped for missing/failing tests; "
          f"{leaked} rejected as already in the SFT set; "
          f"{repeated} rejected as duplicate eval prompts",
          file=sys.stderr)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--skip", type=int, default=20000,
                   help="Training-selected rows to skip. MUST equal the SFT run's "
                        "--max_rows (default 20000) or the sets overlap.")
    p.add_argument("--max_rows", type=int, default=500,
                   help="Held-out prompts to emit.")
    p.add_argument("--min_test_score", type=float, default=1.0,
                   help="Must match the SFT run's --min_test_score.")
    p.add_argument("--val_group", default="opencodeinstruct_heldout",
                   help="Written to every row, so pooled evals report this slice separately.")
    p.add_argument("--output", default=os.path.join("data", "opencodeinstruct_eval.jsonl"))
    args = p.parse_args(argv)

    from datasets import load_dataset

    stream = load_dataset(DATASET, split="train", streaming=True)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    n = 0
    with open(args.output, "w") as f:
        for rec in build(stream, args.skip, args.max_rows,
                         args.min_test_score, args.val_group):
            f.write(json.dumps(rec) + "\n")
            n += 1
    print(f"Wrote {n} held-out eval prompts to {args.output}")
    if n < args.max_rows:
        print(f"WARNING: asked for {args.max_rows}, got {n} - dataset ran out.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
