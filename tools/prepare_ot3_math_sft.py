#!/usr/bin/env python3
"""Build the arm-A math SFT set from OpenThoughts-3 (Apache-2.0; QwQ-32B reasoning traces).

Output: JSONL rows ``{"messages": [{"role": "user", ...}, {"role": "assistant", ...}], "id", "source"}``
for ``training_sessions_cookbook.sft.train --template hf --reasoning auto``.

Format choices, so SFT and the later GRPO / OPD stages see one format:

* user content = ``make_math_observation(problem)``: the same Qwen ``\\boxed{}`` instruction the
  math env puts on every RL prompt;
* assistant content = the trace with its leading ``<think>`` removed. With ``--reasoning auto`` the
  model's chat template already renders an OPEN ``<think>\\n`` before the assistant turn, so the
  target is ``<reasoning> </think> <answer>`` - the model learns to reason inside the block, close
  it and answer. (Supervising answers inside an unclosed think block is the failure documented in
  the SFT-damage report.)

Filters: math domain only; a closed ``</think>``; a ``\\boxed{}`` in the answer part; no overlap
with AIME 24/25/26 or MATH-500 (same normalised key as the RL data build); estimated length under
``--max_tokens``. A seeded sample of ``--n_train`` + ``--n_eval`` rows is written.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training_sessions_cookbook.rl.envs.competition_math import (  # noqa: E402
    make_math_observation,
    problem_key,
)


def eval_keys(data_dir: str) -> set:
    keys = set()
    for name in ("aime24", "aime25", "aime26", "math500"):
        path = os.path.join(data_dir, f"{name}.jsonl")
        if os.path.exists(path):
            for line in open(path):
                keys.add(problem_key(json.loads(line)["problem"]))
    return keys


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shards", required=True, help="glob of OpenThoughts-3 parquet shards")
    p.add_argument("--math_data_dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n_train", type=int, default=19200, help="<= 0 keeps every usable row (minus n_eval)")
    p.add_argument("--n_eval", type=int, default=512)
    p.add_argument("--max_tokens", type=int, default=60000, help="estimated at 3.5 chars/token")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep_dups", action="store_true", help="keep every clean trace of a problem (OT3 has several per problem)")
    a = p.parse_args()

    banned = eval_keys(a.math_data_dir)
    seen, rows, stats = set(), [], {"math": 0, "no_close": 0, "no_box": 0, "eval_overlap": 0, "too_long": 0, "dup": 0}
    for path in sorted(glob.glob(a.shards)):
        for r in pq.read_table(path).to_pylist():
            if r.get("domain") != "math":
                continue
            stats["math"] += 1
            conv = r["conversations"]
            user = next((c["value"] for c in conv if c["from"] == "human"), None)
            asst = next((c["value"] for c in conv if c["from"] == "gpt"), None)
            if not user or not asst:
                continue
            if "</think>" not in asst:
                stats["no_close"] += 1; continue
            answer_part = asst.rsplit("</think>", 1)[1]
            if "\\boxed" not in answer_part:
                stats["no_box"] += 1; continue
            key = problem_key(user)
            if key in banned:
                stats["eval_overlap"] += 1; continue
            if key in seen and not a.keep_dups:
                stats["dup"] += 1; continue
            if (len(user) + len(asst)) / 3.5 > a.max_tokens:
                stats["too_long"] += 1; continue
            seen.add(key)
            target = asst.lstrip()
            if target.startswith("<think>"):
                target = target[len("<think>"):].lstrip("\n ")
            rows.append({"id": f"ot3-{len(rows)}", "source": r.get("source"),
                         "messages": [{"role": "user", "content": make_math_observation(user)},
                                      {"role": "assistant", "content": target}]})
    if a.n_train <= 0:
        a.n_train = len(rows) - a.n_eval
    need = a.n_train + a.n_eval
    if len(rows) < need:
        sys.exit(f"only {len(rows)} usable rows < {need}; download more shards. stats={stats}")
    random.Random(a.seed).shuffle(rows)
    keep = rows[:need]
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    with open(a.output, "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    lens = sorted(len(r["messages"][1]["content"]) for r in keep)
    print(json.dumps({"usable": len(rows), "written": len(keep), "filters": stats,
                      "assistant_chars_p50": lens[len(lens) // 2], "p95": lens[int(0.95 * len(lens))]}))


if __name__ == "__main__":
    main()
