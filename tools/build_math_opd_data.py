#!/usr/bin/env python3
"""Rebuild every data file the ``math_opd`` recipe uses, from public sources downloaded at
run time. No dataset content ships with the recipe; only ``recipes/math_opd/val_ids.txt``
(375 Skywork-OR1 row IDs) is committed.

Stages (each is skipped when its outputs already exist):

1. ``math``  - Skywork-OR1 (``Skywork/Skywork-OR1-RL-Data``, math split), AIME 2024/2025/2026 and
   MATH-500, via ``tools/download_math_data.py``.
2. ``pools`` - the training prompts ``skywork_d32_5to16_noval.jsonl``, built exactly as in the
   experiments: ``load_train_rows('skywork', seed=0)`` (dedup, AIME/MATH-500 overlaps dropped,
   seeded shuffle), then the rows R1-Distill-Qwen-32B gets wrong 5-16 times out of 16, as the
   de-duplicated union of the 5-15 rows (first) and the 13-16 rows, shuffled with seed 0, minus
   the validation IDs. The two-step union reproduces the experiments' row order.
3. ``val``   - the held-out validation slice: the rows of ``val_ids.txt`` (chosen as 3 difficulty
   strata of Skywork rows never used for training, screened by the starting model; see the README).
4. ``ot3``   - the SFT set: OpenThoughts-3 (``open-thoughts/OpenThoughts3-1.2M``) shards
   ``train-00000..00099`` downloaded with ``huggingface_hub``, then ``tools/prepare_ot3_math_sft.py``
   with its defaults (19,200 train + 512 eval rows, seed 0).

  python tools/build_math_opd_data.py --out data/math_opd            # everything
  python tools/build_math_opd_data.py --out data/math_opd --stages pools,val
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

VAL_IDS = os.path.join(ROOT, "training_sessions_cookbook", "recipes", "math_opd", "val_ids.txt")
DIFF_KEY = "DeepSeek-R1-Distill-Qwen-32B"
OT3_REPO = "open-thoughts/OpenThoughts3-1.2M"
OT3_SHARDS = [f"data/train-{i:05d}-of-00120.parquet" for i in range(100)]
POOL_KEYS = ("id", "problem", "answer", "source", "model_difficulty")


def sha16(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def write_rows(path: str, rows) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in POOL_KEYS if k in r}) + "\n")
    print(f"  wrote {path}: {len(rows)} rows, sha256 {sha16(path)}")


def difficulty(row) -> int:
    md = row.get("model_difficulty") or {}
    if isinstance(md, str):
        import ast
        md = ast.literal_eval(md)
    return int(md.get(DIFF_KEY, -1))


def stage_math(math_dir: str) -> None:
    if os.path.exists(os.path.join(math_dir, "skywork_or1_math.jsonl")):
        print("  math: already present")
        return
    subprocess.run([sys.executable, os.path.join(HERE, "download_math_data.py"), "--output_dir", math_dir], check=True)


def stage_pools(math_dir: str, pool_dir: str, val_ids: set) -> None:
    from training_sessions_cookbook.rl.envs.competition_math import load_train_rows
    os.makedirs(pool_dir, exist_ok=True)
    rows = load_train_rows(math_dir, "skywork", seed=0)
    d13 = [r for r in rows if 13 <= difficulty(r) <= 16]
    d515 = [r for r in rows if 5 <= difficulty(r) <= 15]
    union = list({r["id"]: r for r in d515 + d13}.values())
    random.Random(0).shuffle(union)
    out = os.path.join(pool_dir, "skywork_d32_5to16_noval.jsonl")
    write_rows(out, [r for r in union if r["id"] not in val_ids])


def stage_val(math_dir: str, out_dir: str, val_ids: list) -> None:
    by_id = {}
    for line in open(os.path.join(math_dir, "skywork_or1_math.jsonl")):
        r = json.loads(line)
        by_id[r["id"]] = r
    missing = [i for i in val_ids if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} validation IDs not found in Skywork-OR1 (e.g. {missing[:3]}); "
                         "the upstream dataset may have changed")
    write_rows(os.path.join(out_dir, "skywork_val400.jsonl"), [by_id[i] for i in val_ids])


def stage_ot3(math_dir: str, out_dir: str, cache_dir: str) -> None:
    out = os.path.join(out_dir, "ot3_math_sft_19712.jsonl")
    if os.path.exists(out):
        print("  ot3: already present")
        return
    from huggingface_hub import hf_hub_download
    shard_dir = os.path.join(cache_dir, "ot3")
    for s in OT3_SHARDS:
        hf_hub_download(OT3_REPO, s, repo_type="dataset", local_dir=shard_dir)
    subprocess.run([sys.executable, os.path.join(HERE, "prepare_ot3_math_sft.py"),
                    "--shards", os.path.join(shard_dir, "data", "train-000*.parquet"),
                    "--math_data_dir", math_dir, "--output", out], check=True)
    print(f"  wrote {out}, sha256 {sha16(out)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default="data/math_opd", help="output directory (math/ and the training, validation and SFT files)")
    p.add_argument("--stages", default="math,pools,val,ot3")
    p.add_argument("--math_dir", default=None, help="default: <out>/math")
    p.add_argument("--cache_dir", default=None, help="download cache (default: <out>/.cache)")
    a = p.parse_args()
    math_dir = a.math_dir or os.path.join(a.out, "math")
    cache = a.cache_dir or os.path.join(a.out, ".cache")
    os.makedirs(a.out, exist_ok=True)
    val_ids = [l.strip() for l in open(VAL_IDS) if l.strip()]
    stages = set(a.stages.split(","))
    if "math" in stages:
        print("[math]"); stage_math(math_dir)
    if "pools" in stages:
        print("[pools]"); stage_pools(math_dir, a.out, set(val_ids))
    if "val" in stages:
        print("[val]"); stage_val(math_dir, a.out, val_ids)
    if "ot3" in stages:
        print("[ot3]"); stage_ot3(math_dir, a.out, cache)


if __name__ == "__main__":
    main()
