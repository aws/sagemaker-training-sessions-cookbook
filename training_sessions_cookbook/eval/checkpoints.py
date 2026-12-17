"""Offline evaluation of saved checkpoints, off the training loop.

In-loop validation blocks training (the next step waits for it), so runs keep
it cheap (one sample per prompt) for learning curves and save sampler weights
periodically. This tool then scores those checkpoints at full fidelity, with
the same prompts, templates and scoring the run used, in a separate
sampling-only session that can run in parallel with other training runs::

    python -m training_sessions_cookbook.eval.checkpoints \\
        --run_folder runs/sdpo-chem_20261015_101500 --samples 16 \\
        --val_temperature 0.6 --val_top_p 0.95 --include_base

For each target (the base model and every checkpoint in the run's
``checkpoints.jsonl`` with a ``sampler_path``) it reports avg@N, a 95%
bootstrap confidence interval over prompts, and unbiased pass@k (Chen et al.,
2021); when the evaluation rows carry a ``val_group`` (the ``math`` env's
pooled AIME 2024 + 2025 + 2026 set: the year), the same statistics per group
under ``by_group``. Results go to ``{run_folder}/eval/eval.jsonl``; every sampled response
goes to ``{run_folder}/eval/validation_examples.jsonl`` (``step`` -1 = base),
so env-specific tools (e.g. ``tools/eval_ifeval.py``) can re-score them.

Checkpoints need sampler weights: periodic ``--save_every`` saves include them,
and the final save does with ``--save_weights_at_end``.

``service`` (the backend) opens a sampling-only session and binds each
checkpoint's model-package ARN. ``--checkpoints base,000010,final`` evaluates a
subset (selectors are ``base``, labels, checkpoint names or step numbers), so
several evaluations of one run can run in parallel, each with its own
``--output_dir``.
Each target's row is appended to ``eval.jsonl`` as soon as it finishes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import time
from typing import Optional, Sequence

from training_sessions_cookbook.rl.config import cfg
from training_sessions_cookbook.service.session import bind_sampling_weights

logger = logging.getLogger(__name__)

BASE_STEP = -1


# === Statistics ===========================================================


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from ``c`` correct out of ``n`` samples (Chen et al., 2021, Eq. 1)."""
    if k > n:
        raise ValueError(f"k={k} exceeds the {n} samples per prompt")
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def bootstrap_ci(values: Sequence[float], *, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean, resampling prompts."""
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int((alpha / 2) * (n_boot - 1))]
    hi = means[int((1 - alpha / 2) * (n_boot - 1))]
    return lo, hi


def summarize(rewards_per_prompt: Sequence[Sequence[float]], *, ks: Sequence[int] = (1,),
              success_threshold: float = 1.0, n_boot: int = 2000) -> dict:
    """avg@N with a bootstrap CI over prompts, plus pass@k for each feasible k."""
    groups = [list(g) for g in rewards_per_prompt if g]
    if not groups:
        return {"num_prompts": 0}
    n = min(len(g) for g in groups)
    per_prompt_mean = [sum(g) / len(g) for g in groups]
    lo, hi = bootstrap_ci(per_prompt_mean, n_boot=n_boot)
    out = {
        "num_prompts": len(groups),
        "samples_per_prompt": n,
        f"avg@{n}": sum(per_prompt_mean) / len(per_prompt_mean),
        f"avg@{n}_ci95": [lo, hi],
    }
    for k in sorted(set(ks) | {1, n}):
        if k <= n:
            correct = [sum(r >= success_threshold - 1e-9 for r in g[:n]) for g in groups]
            out[f"pass@{k}"] = sum(pass_at_k(n, c, k) for c in correct) / len(groups)
    return out


def summarize_by_group(val_dataset, rewards_per_prompt: Sequence[Sequence[float]], *,
                       ks: Sequence[int] = (1,), success_threshold: float = 1.0,
                       n_boot: int = 2000) -> dict:
    """:func:`summarize` per ``val_group`` (e.g. per AIME year of a pooled set); ``{}`` without groups."""
    from training_sessions_cookbook.rl.validation import val_groups

    groups = val_groups(val_dataset)
    if groups is None:
        return {}
    return {name: summarize([r for g, r in zip(groups, rewards_per_prompt) if g == name],
                            ks=ks, success_threshold=success_threshold, n_boot=n_boot)
            for name in sorted(set(groups))}


# === Run folder ===========================================================


def parse_selectors(text: Optional[str]) -> set:
    """``"base,000010,final"`` -> ``{"base", "000010", 10, "final"}`` (digits also match steps)."""
    selectors: set = set()
    for item in (text or "").split(","):
        item = item.strip()
        if item:
            selectors.add(item)
            if item.isdigit():
                selectors.add(int(item))
    return selectors


def _checkpoint_rows(run_folder: str) -> list[dict]:
    """Rows of ``checkpoints.jsonl`` with sampler weights (deduplicated), plus label and name."""
    path = os.path.join(run_folder, "checkpoints.jsonl")
    if not os.path.exists(path):
        return []
    rows, seen = [], set()
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            arn = rec.get("sampler_path")
            step = rec.get("step")
            label = "final" if rec.get("final") or rec.get("name") == "final" else f"step-{step}"
            if not arn or arn in seen:
                continue
            seen.add(arn)
            rows.append({"step": int(step) if step is not None else 0, "label": label,
                         "name": rec.get("name"), "arn": arn})
    return rows


def _selected(row: dict, steps: set) -> bool:
    return row["step"] in steps or row["label"] in steps or row["name"] in steps


def checkpoint_targets(run_folder: str, *, include_base: bool = False,
                       steps: Optional[set] = None) -> list[dict]:
    """Eval targets from a run's ``checkpoints.jsonl``: ``[{"step", "label", "arn"}]``.

    ``arn`` is the row's ``sampler_path``, a model-package ARN.
    ``steps`` (see :func:`parse_selectors`)
    keeps the checkpoints whose step, label or name it contains.
    """
    targets = [{"step": BASE_STEP, "label": "base", "arn": None}] if include_base else []
    for row in _checkpoint_rows(run_folder):
        if steps is None or _selected(row, steps):
            targets.append({k: row[k] for k in ("step", "label", "arn")})
    return targets


def unmatched_selectors(run_folder: str, text: str) -> list[str]:
    """Items of a selector list (other than ``base``) that name no checkpoint with sampler weights."""
    rows = _checkpoint_rows(run_folder)
    items = [i.strip() for i in text.split(",") if i.strip() and i.strip() != "base"]
    return [i for i in items if not any(_selected(r, parse_selectors(i)) for r in rows)]


def build_eval_args(config_path: str, overrides: Sequence[str] = ()):
    """Re-parse a run's ``config.json`` with the parser that produced it."""
    with open(config_path) as f:
        config = json.load(f)
    env_type = config.get("env_type", "gsm8k")
    method = config.get("distill_method")
    if method:
        from training_sessions_cookbook.distill.train import build_parser, parse_with_config
        parser = build_parser(method, envs=(env_type,))
    else:
        from training_sessions_cookbook.rl.train import build_parser, parse_with_config
        parser = build_parser(envs=(env_type,))
    return parse_with_config(parser, ["--config", config_path, *overrides])


# === Evaluation =============================================================


def open_eval_backend(args, name: str):
    """The sampling backend for ``--backend name`` (``delete_session`` + ``close`` tear it down)."""
    if name == "service":
        return _open_backend(args)
    raise ValueError(f"unknown --backend {name!r}; expected 'service'")


def _open_backend(args):
    """A sampling-only session wrapped as a ServiceBackend (for sample_async / params)."""
    from sagemaker.train.training_session import AdamParams, LossFunction, SamplingParams

    from training_sessions_cookbook.rl.backends.service import ServiceBackend
    from training_sessions_cookbook.service import open_session

    name = f"{args.run_name}-eval-{int(time.time())}"[:63]
    svc, tc, tokenizer = open_session(
        session_name=name, base_model_arn=args.base_model_arn,
        model_package_group_arn=args.model_package_group_arn, role_arn=args.role_arn,
        output_s3_path=args.output_s3_path, lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha, region=args.region,
        user_metadata={"run_name": str(args.run_name), "role": "checkpoint-eval"},
    )
    backend = ServiceBackend(
        args=args, svc=svc, tc=tc, sampling_client=None, tokenizer=tokenizer,
        types={"SamplingParams": SamplingParams, "AdamParams": AdamParams,
               "LossFunction": LossFunction},
    )
    backend._session_name = name
    return backend


async def evaluate_targets(args, targets: list[dict], out_dir: str, *, backend,
                           ks: Sequence[int] = (1,), success_threshold: float = 1.0) -> list[dict]:
    """Score each target with the run's ValidationRunner; return one record per target.

    A target's ``arn`` is bound through ``backend.training_client`` as a model
    package ARN; ``None`` samples the base model. Each record is appended
    to ``{out_dir}/eval.jsonl`` as soon as its target finishes.
    """
    from training_sessions_cookbook.rl.dataset import _build_val_dataset
    from training_sessions_cookbook.rl.envs import get_env_factory
    from training_sessions_cookbook.rl.runstate import set_shared_dataset
    from training_sessions_cookbook.rl.train import build_template_fn
    from training_sessions_cookbook.rl.validation import _BUILTIN_VAL_ENVS, ValidationRunner

    os.makedirs(out_dir, exist_ok=True)
    tokenizer = backend.tokenizer
    template_fn = build_template_fn(args, tokenizer)
    env_factory = None
    if args.env_type not in _BUILTIN_VAL_ENVS:
        # Say out loud that this env is for SCORING ONLY. The empty shared dataset
        # below was meant to convey that, but a builder cannot distinguish "[] on
        # purpose" from "not populated yet", so math/mcq/sciknoweval each went ahead
        # and loaded their TRAINING split - data an eval host has no reason to hold.
        # See rl/envs/__init__.py::eval_only for the three failures this caused.
        args.env_eval_only = True
        set_shared_dataset(args, [])
        env_factory = get_env_factory(args.env_type, args)
    val_dataset = _build_val_dataset(args)
    if not val_dataset:
        raise SystemExit("no evaluation set: the run's config defines no validation "
                         "dataset (--val_dataset_path / --val_code_split / env val split)")
    shard = getattr(args, "val_prompt_shard", None)
    if shard:
        k, n = shard
        # STRIDED, not contiguous: shard k takes every n-th prompt, so a shard that finishes on its
        # own is an unbiased subsample of the whole set rather than a biased prefix. That matters
        # because the point of sharding is surviving preemption - partial coverage has to still be
        # readable. Pool shards by concatenating their rewards_per_prompt.
        full = len(val_dataset)
        val_dataset = val_dataset[k::n]
        logger.info("prompt shard %d/%d: %d of %d prompts (strided)", k, n, len(val_dataset), full)
        if not val_dataset:
            raise SystemExit(f"prompt shard {k}/{n} is empty: only {full} prompts in the set")
    runner = ValidationRunner(val_dataset, 0, out_dir, args.env_type, env_factory=env_factory)
    tc = backend.training_client

    records = []
    for target in targets:
        t0 = time.time()
        if target["arn"]:
            await asyncio.to_thread(bind_sampling_weights, tc, target["arn"])
            client = tc.create_sampling_client(model_package_arn=target["arn"])
        else:
            client = tc.create_sampling_client()  # ARN-less = the base model
        metrics = await runner.run_validation(
            target["step"], client, tokenizer, template_fn, args, backend)
        record = {
            **target,
            **({"prompt_shard": f"{shard[0]}/{shard[1]}", "n_prompts_in_shard": len(val_dataset)}
               if shard else {}),
            **summarize(runner.last_rewards_per_prompt, ks=ks,
                        success_threshold=success_threshold),
            "val_metrics": metrics,
            "seconds": round(time.time() - t0, 1),
        }
        by_group = summarize_by_group(val_dataset, runner.last_rewards_per_prompt, ks=ks,
                                      success_threshold=success_threshold)
        if by_group:
            record["by_group"] = by_group
        records.append(record)
        with open(os.path.join(out_dir, "eval.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info("%s: %s", target["label"], {k: v for k, v in record.items()
                                                 if k.startswith(("avg@", "pass@"))})
    return records


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run_folder", help="Run folder with config.json and checkpoints.jsonl.")
    src.add_argument("--config", help="A run config.json; pair with --checkpoint.")
    p.add_argument("--checkpoint", action="append", default=[],
                   help="Sampler weights to evaluate (repeatable): a model package ARN.")
    p.add_argument("--include_base", action="store_true", help="Also evaluate the base model.")
    p.add_argument("--checkpoints", default=None,
                   help="Comma-separated subset to evaluate: 'base', labels (step-10, final), "
                        "checkpoint names (000010) or step numbers; default every checkpoint.")
    p.add_argument("--steps", default=None,
                   help="Comma-separated steps (or 'final') to evaluate; same as --checkpoints.")
    p.add_argument("--backend", choices=["service"], default=None,
                   help="Where to sample (default: the run's --backend).")
    p.add_argument("--concurrency", type=int, default=None,
                   help="Concurrent sample requests (default: the run's --num_rollout_workers).")
    p.add_argument("--samples", type=int, default=16, help="Samples per prompt (avg@N).")
    p.add_argument("--pass_k", default="1,4", help="Comma-separated k for pass@k.")
    p.add_argument("--val_temperature", type=float, default=None)
    p.add_argument("--val_top_p", type=float, default=None)
    p.add_argument("--val_prompt_shard", default=None, metavar="K/N",
                   help="Score only prompt shard K of N (0-indexed), taken STRIDED "
                        "(dataset[K::N]) so a shard is an unbiased subsample, not a prefix. For "
                        "surviving preemption: a 210-prompt gate as 5 shards is 5 jobs of ~27 min "
                        "each instead of one 2.25 h job that loses everything when displaced. "
                        "Pool shards by concatenating their per-prompt rewards. Off by default.")
    p.add_argument("--val_max_prompts", type=int, default=None,
                   help="Cap the evaluation set (default: the whole set).")
    p.add_argument("--max_tokens", type=int, default=None, help="Default: the run's.")
    p.add_argument("--success_threshold", type=float, default=1.0,
                   help="Reward at or above which a sample counts as correct for pass@k.")
    p.add_argument("--output_dir", default=None, help="Default: {run_folder}/eval.")
    return p


def main(argv=None) -> list[dict]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    opts = build_parser().parse_args(argv)
    config_path = opts.config or os.path.join(opts.run_folder, "config.json")
    overrides = ["--val_samples_per_prompt", str(opts.samples)]
    for flag in ("val_temperature", "val_top_p", "val_max_prompts", "max_tokens"):
        value = getattr(opts, flag)
        if value is not None:
            overrides += [f"--{flag}", str(value)]
    if opts.concurrency is not None:
        overrides += ["--num_rollout_workers", str(opts.concurrency)]
    if opts.backend is not None:
        overrides += ["--backend", opts.backend]
    args = build_eval_args(config_path, overrides)
    if opts.val_max_prompts is None:
        args.val_max_prompts = None  # whole evaluation set, whatever the run used
    # Parse K/N here rather than in argparse so the error names the flag and the bad value. The
    # shard is applied in evaluate_targets AFTER the full set is built, so it composes with
    # val_max_prompts being None (the whole set) rather than fighting the loaders' own caps.
    args.val_prompt_shard = None
    if opts.val_prompt_shard:
        try:
            k_str, n_str = opts.val_prompt_shard.split("/")
            k, n = int(k_str), int(n_str)
        except ValueError:
            raise SystemExit(f"--val_prompt_shard must be K/N, got {opts.val_prompt_shard!r}")
        if n < 1 or not 0 <= k < n:
            raise SystemExit(f"--val_prompt_shard needs 1<=N and 0<=K<N, got {k}/{n}")
        args.val_prompt_shard = (k, n)
    backend_name = cfg(args, "backend")

    steps = None
    include_base = opts.include_base
    selection = ",".join(s for s in (opts.steps, opts.checkpoints) if s)
    if selection:
        steps = parse_selectors(selection)
        include_base = include_base or "base" in steps
        steps.discard("base")
    if opts.run_folder:
        if selection:
            missing = unmatched_selectors(opts.run_folder, selection)
            if missing:
                raise SystemExit(f"no checkpoint with sampler weights matches {missing} in "
                                 f"{opts.run_folder}/checkpoints.jsonl")
        targets = checkpoint_targets(opts.run_folder, include_base=include_base, steps=steps)
        out_dir = opts.output_dir or os.path.join(opts.run_folder, "eval")
    else:
        targets = ([{"step": BASE_STEP, "label": "base", "arn": None}] if include_base else [])
        targets += [{"step": i, "label": f"checkpoint-{i}", "arn": a}
                    for i, a in enumerate(opts.checkpoint)]
        out_dir = opts.output_dir or "eval_results"
    if not targets:
        raise SystemExit("nothing to evaluate: no checkpoints with sampler weights "
                         "(save with --save_every / --save_weights_at_end) and no --include_base")

    ks = [int(k) for k in opts.pass_k.split(",") if k]
    backend = open_eval_backend(args, backend_name)
    try:
        return asyncio.run(evaluate_targets(args, targets, out_dir, backend=backend, ks=ks,
                                            success_threshold=opts.success_threshold))
    finally:
        try:
            backend.delete_session()
        finally:
            backend.close()


if __name__ == "__main__":
    main()
