"""DPO preference training over a SageMaker Training Session.

The service computes the DPO loss, its gradient and its metrics when a training
call names ``loss_fn="dpo_sigmoid"``. The client's job is the data: render each
pair, pack it into one datum (:mod:`.dpo`), and supply the reference model's
per-token log-probs. Each run:

1. **Reference pass, once, before the first ``optim_step``.** Until its first
   update the trainer *is* the reference model: the base model, because a
   fresh LoRA adapter starts at zero. For every batch the run will use (train
   and eval), the pairs are packed without ``ref_log_prob`` and sent in
   ``forward(loss_fn="dpo_sigmoid", loss_fn_config={"beta": beta,
   "reference_free": True})``; the returned log-probs are split per pair and
   attached as ``ref_log_prob``. The values are cached to
   ``{run_folder}/dpo_reference.npz``: after the first update the trainer
   can't score them again, so ``--resume`` needs that file.
2. **Baseline:** one held-out ``forward`` before the first update, logged as
   the ``pre_training_baseline`` record (``--eval_at_start``).
3. **Each step:** pack the batch, submit ``forward_backward(loss_fn=
   "dpo_sigmoid")`` and ``optim_step`` back to back, then await both.
4. **Every ``--eval_every`` steps:** ``forward(loss_fn="dpo_sigmoid")`` on the
   held-out pairs, logged as ``dpo/eval_*``.

Every call of a batch (its reference forward, its training call, its eval
forward) goes out in the same request groups (:func:`request_groups`), so each
pair's reference comes from a request with the same pairs as the one it trains
in.

Before the first update the policy equals the reference, so with a reference
and no SFT term every DPO loss should be ln 2. The run checks the baseline's
``dpo/eval_loss`` and the first trained step's ``dpo/loss`` and warns when a
gap exceeds its tolerance; ``--strict_checks`` stops the run instead.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from training_sessions_cookbook.service import checkpoint_utils, learning_rate, open_session
from training_sessions_cookbook.service.config_file import apply_config_defaults, parse_known_config_path
from training_sessions_cookbook.service.console import (
    format_metric_values,
    print_kv_table,
    print_run_banner,
    setup_console_logging,
)
from training_sessions_cookbook.service.logprobs import forward_logprob_rows
from training_sessions_cookbook.service.mlflow_log import add_mlflow_args
from training_sessions_cookbook.service.runlog import RunLog
from training_sessions_cookbook.service.session_watchdog import NullWatchdog, SessionWatchdog

from .dpo import (
    LOSS_METRIC,
    REF_KEY,
    check_first_step_improvement,
    check_initial_loss,
    combine_request_metrics,
    dpo_metrics,
    expand_reference,
    expects_ln2_at_start,
    initial_loss_gap,
    loss_fn_config,
    pack_pair,
    pair_reference,
    validate_loss_settings,
    weighted_mean_metrics,
)
from .dpo_data import DpoPair, build_dpo_batches

logger = logging.getLogger(__name__)

SDK_UPGRADE_MESSAGE = (
    "This recipe needs a sagemaker-train release that supports loss_fn='dpo_sigmoid' "
    "(LossFunction.DPO_SIGMOID). Upgrade with: pip install -U sagemaker-train"
)


@dataclass(frozen=True)
class _Sdk:
    """The SDK types the loop needs, resolved lazily so the module imports without the SDK."""

    dpo_loss: Any
    AdamParams: Any


def _sdk_version() -> str:
    try:
        from importlib.metadata import version

        return version("sagemaker-train")
    except Exception:
        return "unknown"


def _resolve_sdk() -> _Sdk:
    """Import the SDK and check it knows ``dpo_sigmoid``; exit with a clear message if not."""
    try:
        from sagemaker.train.training_session import AdamParams, LossFunction
    except ImportError as exc:
        raise SystemExit(f"sagemaker-train is not installed. {SDK_UPGRADE_MESSAGE}") from exc
    dpo_loss = getattr(LossFunction, "DPO_SIGMOID", None)
    if dpo_loss is None:
        raise SystemExit(
            f"The installed sagemaker-train ({_sdk_version()}) has no LossFunction.DPO_SIGMOID. "
            + SDK_UPGRADE_MESSAGE
        )
    return _Sdk(dpo_loss=dpo_loss, AdamParams=AdamParams)


# === Arg parsing ===


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DPO preference training on a SageMaker Training Session")

    # SageMaker required
    parser.add_argument("--training_session_name", type=str, default=None)
    parser.add_argument("--base_model_arn", type=str, required=True)
    parser.add_argument("--model_package_group_arn", type=str, required=True)
    parser.add_argument("--role_arn", type=str, required=True)
    parser.add_argument("--output_s3_path", type=str, required=True)
    parser.add_argument("--region", type=str, default="us-west-2")

    # Model
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=64)

    # Dataset
    parser.add_argument("--dataset_path", type=str, default="HuggingFaceH4/ultrafeedback_binarized",
                        help="HuggingFace dataset, or a local .jsonl with prompt/chosen/rejected.")
    parser.add_argument("--dataset_revision", type=str, default=None,
                        help="Commit (or tag) of a HuggingFace hub dataset to load, so a hub "
                             "update can't change the rows. Ignored, with a warning, for a "
                             "local path (a .jsonl file or a dataset folder).")
    parser.add_argument("--train_split", type=str, default=None)
    parser.add_argument("--eval_split", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=64, help="Preference pairs per step.")
    parser.add_argument("--max_length", type=int, default=4096,
                        help="Longest side (prompt + one reply), in tokens; longer pairs are dropped.")
    parser.add_argument("--packed_row_token_limit", type=int, default=None,
                        help="Drop pairs whose packed row (both sides, plus one token) exceeds "
                             "this. Unset: --max_length alone bounds it.")
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--eval_size", type=int, default=None)
    parser.add_argument("--eval_ratio", type=float, default=0.1)

    # DPO objective (sent as loss_fn_config)
    parser.add_argument("--beta", type=float, default=0.1,
                        help="Temperature on the implicit reward; > 0.")
    parser.add_argument("--label_smoothing", type=float, default=0.0,
                        help="Conservative-DPO label smoothing, in [0, 0.5).")
    parser.add_argument("--reference_free", action="store_true",
                        help="Train without a reference model (no reference pass).")
    parser.add_argument("--sft_weight", type=float, default=0.0,
                        help="Adds sft_weight x the chosen side's mean NLL to the loss; >= 0.")

    # Checks before the first update
    parser.add_argument("--initial_loss_tolerance", type=float, default=0.05,
                        help="Warn when the first trained step's dpo/loss is further than this "
                             "from ln 2 (with a reference and no SFT term).")
    parser.add_argument("--check_first_step", action="store_true",
                        help="After the first trained step's update, re-run its batch "
                             "forward-only and check the loss dropped (one extra forward pass).")
    parser.add_argument("--min_first_step_improvement", type=float, default=1e-4)
    parser.add_argument("--eval_at_start", action=argparse.BooleanOptionalAction, default=True,
                        help="Run one held-out pass before the first update, as a baseline "
                             "(the in-loop step-0 eval is then skipped). Only when "
                             "--eval_every > 0 and there are eval pairs.")
    parser.add_argument("--initial_eval_loss_tolerance", type=float, default=1e-3,
                        help="Warn when the baseline's dpo/eval_loss is further than this from "
                             "ln 2 (with a reference and no SFT term). It sends the eval pairs "
                             "in the requests the reference pass scored them in, so the gap "
                             "should be numerical noise only.")
    parser.add_argument("--strict_checks", action="store_true",
                        help="Stop the run when a check before the first update (the baseline "
                             "or the first trained step) fails, instead of warning.")

    # Training
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--rolling_save_every", type=int, default=0)
    parser.add_argument("--checkpoint_ttl_seconds", type=int, default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the newest checkpoint in {log_path}/checkpoints.jsonl "
                             "(needs the reference log-probs cached in that folder before "
                             "the first step; requires --log_path).")
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--eval_every", type=int, default=50,
                        help="Run a held-out forward pass every N steps (0 = off).")
    parser.add_argument("--lr_schedule", type=str, default="linear",
                        choices=["linear", "cosine", "constant"])
    parser.add_argument("--warmup_steps", type=int, default=0)

    # Adam
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.95)
    parser.add_argument("--adam_eps", type=float, default=1e-8)

    # Logging
    parser.add_argument("--log_path", type=str, default="results/dpo_service")
    add_mlflow_args(parser)
    parser.add_argument("--config", default=None,
                        help="Path to a JSON config whose keys become argparse "
                             "defaults; explicit CLI flags override them.")
    return parser


def parse_args(argv=None):
    """Parse ``argv`` with ``--config`` file support (two-pass, like the other recipes)."""
    parser = build_parser()
    config_path = parse_known_config_path(argv)
    if config_path is not None:
        apply_config_defaults(parser, config_path)
    return parser.parse_args(argv)


# === Reference pass ==================================================
#
# Reference values are kept for reply positions only (from each side's first
# trained position), as float32: the loss reads ref_log_prob only where the
# weight is non-zero, so the prompt before the reply is sent as 0.0. A pair
# whose reference the service would refuse is stored as None and left out at
# packing time.

PairRef = tuple[np.ndarray, np.ndarray]

# Bumped when the cache's meaning changes, so an older cache is never reused.
# v2: each batch is scored in request groups (:func:`request_groups`).
REFERENCE_CACHE_VERSION = "dpo-trainer-reference-v2"


def reference_loss_fn_config(beta: float) -> dict[str, Any]:
    """The ``loss_fn_config`` of the reference ``forward``: no ``ref_log_prob`` is sent."""
    return {"beta": float(beta), "reference_free": True}


def _input_length(datum: dict) -> int:
    return sum(len(c["tokens"]) for c in datum["modelInput"]["chunks"])


# === Request groups ==================================================
#
# The SDK sends one call as several requests when its estimated payload passes
# 10,000,000 bytes (10 bytes per token or value) or 1,024 datums. A training
# datum carries ref_log_prob and a reference datum doesn't, so left to the SDK
# the same pairs would be cut at different points for the two calls. The recipe
# cuts each batch itself, into groups below both limits, and sends every call of
# a batch one group at a time, with the same groups.

MAX_REQUEST_PAIRS = 1024
# Below the SDK's 10,000,000, so an estimate that differs a little from the
# SDK's can't make it cut a group again.
MAX_REQUEST_ESTIMATED_BYTES = 8_000_000


def _estimated_bytes(datum: dict, *, with_reference: bool) -> int:
    """The SDK's size estimate of ``datum`` (10 bytes per token or value), plus a ``ref_log_prob`` row."""
    values = _input_length(datum)
    inputs = datum.get("lossFnInputs") or {}
    for tensor in inputs.values():
        data = tensor.get("data") if isinstance(tensor, dict) else None
        if isinstance(data, list):
            values += len(data)
    if with_reference and REF_KEY not in inputs:
        values += _input_length(datum)  # one reference value per target token
    return 10 * values


def _group_datums(datums: list[dict], *, with_reference: bool) -> list[list[int]]:
    groups: list[list[int]] = []
    current: list[int] = []
    size = 0
    for i, datum in enumerate(datums):
        n = _estimated_bytes(datum, with_reference=with_reference)
        if current and (size + n > MAX_REQUEST_ESTIMATED_BYTES or len(current) >= MAX_REQUEST_PAIRS):
            groups.append(current)
            current, size = [], 0
        current.append(i)
        size += n
    if current:
        groups.append(current)
    return groups


def request_groups(batch: list[DpoPair], *, with_reference: bool) -> list[list[int]]:
    """The pair indices of each request a call on ``batch`` sends, in order.

    Computed from the pairs' lengths alone, so the reference forward, the
    training call and the eval forward of a batch use the same groups. Each
    group stays within :data:`MAX_REQUEST_PAIRS` and
    :data:`MAX_REQUEST_ESTIMATED_BYTES` as the training call sends it
    (``with_reference``: its datums carry ``ref_log_prob``), so the SDK sends
    each group as one request. A pair larger than the byte limit goes alone.
    """
    datums = [pack_pair(*pair.sides()) for pair in batch]
    return _group_datums(datums, with_reference=with_reference)


def _request_label(what: str, g: int, n: int) -> str:
    return what if n == 1 else f"{what}, request {g + 1}/{n}"


async def reference_for_batch(training_client, batch: list[DpoPair], *, beta, sdk, watchdog,
                              what: str = "reference") -> list[PairRef | None]:
    """Score one batch's reference on the trainer; ``None`` for a pair that can't be sent.

    One ``forward`` per request group (:func:`request_groups`), all submitted,
    then awaited in order. Must run before the first ``optim_step``: only then
    do the trainer's weights equal the reference model's.
    """
    if not batch:
        return []
    sides = [pair.sides() for pair in batch]
    datums = [pack_pair(chosen, rejected) for chosen, rejected in sides]
    groups = _group_datums(datums, with_reference=True)
    ops = []
    for group in groups:
        ops.append(await training_client.forward_async(
            [datums[i] for i in group], loss_fn=sdk.dpo_loss,
            loss_fn_config=reference_loss_fn_config(beta)))
    rows: list[Any] = [None] * len(datums)
    for g, (group, op) in enumerate(zip(groups, ops)):
        result = await watchdog.guard(op.result_async(), what=_request_label(what, g, len(groups)))
        group_rows = forward_logprob_rows(getattr(result, "loss_fn_outputs", None),
                                          [_input_length(datums[i]) for i in group])
        for i, row in zip(group, group_rows):
            rows[i] = row
    out: list[PairRef | None] = []
    for (chosen, rejected), row in zip(sides, rows):
        ref = pair_reference(row, chosen, rejected)
        out.append(None if ref is None else (np.asarray(ref[0], dtype=np.float32),
                                             np.asarray(ref[1], dtype=np.float32)))
    return out


async def score_reference(training_client, batches: list[list[DpoPair]], *, beta, sdk, watchdog,
                          label: str) -> list[list[PairRef | None]]:
    """One reference ``forward`` per batch, in order, so each call is the size of a training call."""
    out = []
    for bi, batch in enumerate(batches):
        out.append(await reference_for_batch(
            training_client, batch, beta=beta, sdk=sdk, watchdog=watchdog,
            what=f"reference {label} ({bi + 1}/{len(batches)})"))
        if (bi + 1) % 10 == 0 or bi + 1 == len(batches):
            logger.info("Reference pass (%s): %d/%d batches", label, bi + 1, len(batches))
    return out


def reference_identity(args, tokenizer) -> dict[str, str]:
    """What the reference values depend on besides the pairs: the model and the tokenizer."""
    return {
        "version": REFERENCE_CACHE_VERSION,
        "base_model_arn": str(args.base_model_arn),
        "tokenizer": str(getattr(tokenizer, "name_or_path", None) or type(tokenizer).__name__),
        "request_limits": f"{MAX_REQUEST_PAIRS} pairs, {MAX_REQUEST_ESTIMATED_BYTES} bytes",
    }


# A model ARN that ends in a version, such as .../huggingface-vlm-qwen3-6-27b/1.23.0.
_VERSIONED_ARN = re.compile(r"/\d+(\.\d+)*$")


def _pins_model_version(base_model_arn) -> bool:
    """Whether ``--base_model_arn`` names one model version (its last segment is a version)."""
    return bool(_VERSIONED_ARN.search(str(base_model_arn)))


def reference_cache_key(batches: list[list[DpoPair]], identity: dict[str, str]) -> str:
    """Hash of the batches' tokens and the reference's identity, to validate a cache.

    A changed dataset, length or batch setting changes the tokens or
    the batches; a changed model or tokenizer changes ``identity``.
    """
    h = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    for batch in batches:
        for p in batch:
            for part in (p.prompt_tokens, p.chosen_tokens, p.rejected_tokens):
                h.update(np.asarray(part, dtype=np.int64).tobytes())
                h.update(b"|")
        h.update(b"#")
    return h.hexdigest()


def _reference_cache_path(run_folder: str) -> str:
    return os.path.join(run_folder, "dpo_reference.npz")


def save_reference_cache(path: str, entries: dict[str, tuple[str, list[list[PairRef | None]]]]) -> None:
    """Write ``{split: (key, per-batch refs)}`` to one ``.npz`` file (about 4 bytes per reply token).

    Written to a temporary file and renamed, so an interrupted write never
    leaves a partial cache that ``--resume`` would read.
    """
    arrays: dict[str, np.ndarray] = {}
    for split, (key, refs) in entries.items():
        flat = [r for batch in refs for r in batch]
        arrays[f"{split}_key"] = np.array(key)
        arrays[f"{split}_batch_sizes"] = np.array([len(b) for b in refs], dtype=np.int64)
        arrays[f"{split}_ok"] = np.array([r is not None for r in flat], dtype=bool)
        arrays[f"{split}_lengths"] = np.array(
            [(len(r[0]), len(r[1])) if r is not None else (0, 0) for r in flat], dtype=np.int64
        ).reshape(-1, 2)
        values = [v for r in flat if r is not None for v in r]
        arrays[f"{split}_values"] = (
            np.concatenate(values).astype(np.float32) if values else np.zeros(0, dtype=np.float32)
        )
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


class ReferenceCacheError(Exception):
    """The reference cache is missing or doesn't match the run."""


_NO_RESCORE = (
    "After the first optim_step the trainer is no longer the reference model, so the "
    "recipe can't score the reference again."
)


def _missing_cache_message(path: str) -> str:
    return (
        f"--resume needs the reference log-probs this run cached before its first step, "
        f"in {path}, and that file is missing. {_NO_RESCORE} Restore the file, or start a "
        f"new run without --resume."
    )


def load_reference_cache(path: str, split: str, key: str) -> list[list[PairRef | None]]:
    """Per-batch refs of ``split``; raises :class:`ReferenceCacheError` when missing or not matching ``key``."""
    if not os.path.exists(path):
        raise ReferenceCacheError(_missing_cache_message(path))
    with np.load(path, allow_pickle=False) as data:
        if f"{split}_key" not in data or str(data[f"{split}_key"]) != key:
            raise ReferenceCacheError(
                f"The reference log-probs cached in {path} don't match this run's {split} "
                f"pairs: the dataset or its settings (such as --max_rows, --max_length, "
                f"--batch_size or --max_steps), the model or the tokenizer differ from the run "
                f"that wrote them, or another version of the recipe wrote them. {_NO_RESCORE} "
                f"Resume with the original settings, or start a new run without --resume."
            )
        sizes = data[f"{split}_batch_sizes"].tolist()
        ok = data[f"{split}_ok"].tolist()
        lengths = data[f"{split}_lengths"].tolist()
        values = data[f"{split}_values"]
    flat: list[PairRef | None] = []
    offset = 0
    for is_ok, (nc, nr) in zip(ok, lengths):
        if not is_ok:
            flat.append(None)
            continue
        flat.append((values[offset:offset + nc], values[offset + nc:offset + nc + nr]))
        offset += nc + nr
    out, i = [], 0
    for n in sizes:
        out.append(flat[i:i + n])
        i += n
    return out


async def prepare_reference(args, training_client, tokenizer, *, sdk, used_batches, eval_batches,
                            run_folder, resuming: bool, watchdog):
    """``(train_refs, eval_refs)``: scored on the trainer for a new run, read from the cache on resume.

    ``resuming`` means a checkpoint was loaded, so the trainer has already been
    updated: the cache is then the only source, and its absence stops the run.
    A new run scores each split, unless the cache already holds that split for
    the same pairs and ``--base_model_arn`` pins a model version; the train
    split is saved as soon as it is scored.
    """
    identity = reference_identity(args, tokenizer)
    cache_path = _reference_cache_path(run_folder)
    train_key = reference_cache_key(used_batches, identity)
    eval_key = reference_cache_key(eval_batches, identity)
    if resuming:
        try:
            train_refs = load_reference_cache(cache_path, "train", train_key)
            eval_refs = load_reference_cache(cache_path, "eval", eval_key) if eval_batches else []
        except ReferenceCacheError as exc:
            raise SystemExit(str(exc)) from exc
        logger.info("Loaded cached reference log-probs: %d train + %d eval batches",
                    len(train_refs), len(eval_refs))
        return train_refs, eval_refs

    # No update has happened yet, so the trainer is the base model, and a split an
    # earlier attempt in this folder already scored (same key: same pairs, batches,
    # model and tokenizer) is reused instead of scored again. Only when the ARN pins
    # a model version: an unversioned ARN can resolve to a newer model than the one
    # the cache was scored on, under the same key.
    reused: dict[str, list[list[PairRef | None]]] = {}
    reusable = _pins_model_version(args.base_model_arn)
    if not reusable and os.path.exists(cache_path):
        logger.info("Not reusing %s: --base_model_arn names no model version, so the model may "
                    "differ from the one the cache was scored on", cache_path)
    for split, key in (("train", train_key), ("eval", eval_key)) if reusable else ():
        try:
            reused[split] = load_reference_cache(cache_path, split, key)
        except (ReferenceCacheError, OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            # Missing, for other pairs, or unreadable: score this split instead.
            if os.path.exists(cache_path) and not isinstance(exc, ReferenceCacheError):
                logger.warning("Ignoring the unreadable reference cache %s: %r", cache_path, exc)
    if reused:
        logger.info("Reusing the %s reference log-probs cached in %s by an earlier attempt",
                    " and ".join(sorted(reused)), cache_path)

    logger.info("Scoring the reference on the trainer (the base model) for %d train + %d eval "
                "batches, before the first update",
                0 if "train" in reused else len(used_batches),
                0 if "eval" in reused else len(eval_batches))
    train_refs = reused.get("train")
    if train_refs is None:
        train_refs = await score_reference(training_client, used_batches, beta=args.beta, sdk=sdk,
                                           watchdog=watchdog, label="train")
        # Saved before the eval pass, so a failed eval call doesn't cost the train pass.
        save_reference_cache(cache_path, {"train": (train_key, train_refs)})
    eval_refs = reused.get("eval")
    if eval_refs is None:
        eval_refs = await score_reference(training_client, eval_batches, beta=args.beta, sdk=sdk,
                                          watchdog=watchdog, label="eval")
    save_reference_cache(cache_path, {"train": (train_key, train_refs),
                                      "eval": (eval_key, eval_refs)})
    return train_refs, eval_refs


# === Packing a step ==================================================


def pack_groups(batch: list[DpoPair], refs: list[PairRef | None] | None) -> tuple[list[list[dict]], dict]:
    """Pack a batch into datums, one list per request group; ``refs=None`` for a reference-free run.

    The groups are :func:`request_groups` of the whole batch, the ones the
    reference pass scored it in, minus the pairs left out here (a pair whose
    reference the service would refuse), so the other pairs keep their
    requests. Returns the groups and the client's own counts (``data/*``):
    each request reports only its own ``dpo/num_pairs``.
    """
    groups: list[list[dict]] = []
    no_reference = 0
    for group in request_groups(batch, with_reference=refs is not None):
        datums: list[dict] = []
        for i in group:
            chosen, rejected = batch[i].sides()
            if refs is None:
                datums.append(pack_pair(chosen, rejected))
                continue
            ref = refs[i]
            if ref is None:
                no_reference += 1
                continue
            datums.append(pack_pair(chosen, rejected, expand_reference(chosen, ref[0].tolist()),
                                    expand_reference(rejected, ref[1].tolist())))
        if datums:
            groups.append(datums)
    lengths = [_input_length(d) for g in groups for d in g]
    counts = {
        "data/num_pairs": len(lengths),
        "data/num_dropped_no_finite_reference": no_reference,
        "data/longest_packed_row": (max(lengths) + 1) if lengths else 0,
        "data/num_tokens": sum(lengths),
        "data/num_requests": len(groups),
    }
    return groups, counts


def pack_batch(batch: list[DpoPair], refs: list[PairRef | None] | None) -> tuple[list[dict], dict]:
    """:func:`pack_groups` with the groups joined into one list of datums."""
    groups, counts = pack_groups(batch, refs)
    return [d for g in groups for d in g], counts


# === Service calls ===================================================


async def _dpo_step(training_client, groups, *, loss_cfg, adam_params, sdk, watchdog) -> dict:
    """One step: a ``forward_backward`` per request group, then ``optim_step``, all submitted, then awaited.

    The service adds the groups' gradients and divides by the step's total
    pair count at ``optim_step``, so the update is the same as one request.
    """
    fb_ops = []
    for datums in groups:
        fb_ops.append(await training_client.forward_backward_async(
            datums, loss_fn=sdk.dpo_loss, loss_fn_config=loss_cfg))
    opt_op = await training_client.optim_step_async(adam_params)
    parts = []
    for g, (datums, op) in enumerate(zip(groups, fb_ops)):
        result = await watchdog.guard(op.result_async(),
                                      what=_request_label("forward_backward", g, len(groups)))
        fb_metrics = getattr(result, "metrics", None) or {}
        if LOSS_METRIC not in dpo_metrics(fb_metrics):
            raise RuntimeError(
                f"forward_backward with loss_fn='dpo_sigmoid' returned no '{LOSS_METRIC}' metric "
                f"(got keys {sorted(fb_metrics)}). The service did not run the DPO loss for this "
                "model."
            )
        parts.append((fb_metrics, len(datums)))
    opt_result = await watchdog.guard(opt_op.result_async(), what="optim_step")

    metrics, others = combine_request_metrics(parts)
    metrics.update({f"train/{k}": v for k, v in others.items()})
    _, opt_metrics = combine_request_metrics([(getattr(opt_result, "metrics", None), 1)])
    metrics.update({f"train/{k}": v for k, v in opt_metrics.items()})
    return metrics


async def _forward_metrics(training_client, groups, *, loss_cfg, sdk, watchdog, what) -> dict:
    """``dpo/*`` metrics of a ``forward`` over one batch's request groups, combined across them.

    Empty when any request returns no ``dpo/loss``.
    """
    ops = []
    for datums in groups:
        ops.append(await training_client.forward_async(datums, loss_fn=sdk.dpo_loss,
                                                       loss_fn_config=loss_cfg))
    parts = []
    for g, (datums, op) in enumerate(zip(groups, ops)):
        result = await watchdog.guard(op.result_async(), what=_request_label(what, g, len(groups)))
        parts.append((dpo_metrics(getattr(result, "metrics", None)), len(datums)))
    # Every request is awaited first; a loss over only some of them would describe part of the batch.
    if not parts or any(LOSS_METRIC not in metrics for metrics, _ in parts):
        return {}
    return combine_request_metrics(parts)[0]


async def _evaluate(training_client, eval_batches, eval_refs, *, loss_cfg, sdk, watchdog) -> dict:
    """Held-out ``dpo/eval_*`` metrics: forward-only, pair-weighted across eval batches."""
    packed = [pack_groups(b, None if eval_refs is None else eval_refs[i])
              for i, b in enumerate(eval_batches)]
    packed = [(groups, counts) for groups, counts in packed if groups]
    parts = []
    for i, (groups, counts) in enumerate(packed):
        m = await _forward_metrics(training_client, groups, loss_cfg=loss_cfg, sdk=sdk,
                                   watchdog=watchdog, what=f"eval forward ({i + 1}/{len(packed)})")
        if LOSS_METRIC in m:
            parts.append((m, counts["data/num_pairs"]))
    if not parts:
        logger.warning("Eval forward returned no '%s' metric; no eval metrics this step.", LOSS_METRIC)
        return {}
    combined = weighted_mean_metrics(parts)
    return {k.replace("dpo/", "dpo/eval_", 1): v for k, v in combined.items()}


async def _baseline_eval(args, runlog, training_client, eval_batches, eval_refs, *, loss_cfg, sdk,
                         watchdog) -> list[str]:
    """Held-out pass before the first update, logged as the ``pre_training_baseline`` record.

    It sends the eval pairs in the requests the reference pass scored them in,
    so with a reference model and no SFT term its ``dpo/eval_loss`` is ln 2 up
    to numerical noise. Returns failure messages.
    """
    metrics = await _evaluate(training_client, eval_batches, eval_refs, loss_cfg=loss_cfg, sdk=sdk,
                              watchdog=watchdog)
    record: dict[str, Any] = {"step": 0, "phase": "pre_training_baseline", **metrics}
    failures: list[str] = []
    loss = metrics.get("dpo/eval_loss")
    if expects_ln2_at_start(args.reference_free, args.sft_weight):
        if loss is None:
            message = ("Baseline check: no dpo/eval_loss (no eval pair could be sent, or the eval "
                       "forward returned none), so the ln 2 check before the first update "
                       "couldn't run.")
        else:
            record["check/initial_eval_loss_gap_from_ln2"] = initial_loss_gap(loss)
            message = check_initial_loss(loss, args.initial_eval_loss_tolerance,
                                         what="Baseline check: dpo/eval_loss",
                                         flag="--initial_eval_loss_tolerance")
        if message:
            failures.append(message)
            logger.warning(message)
    if metrics:
        logger.info("Baseline eval (before any update): loss=%.6f accuracy=%.3f reward_margin=%.4f",
                    metrics.get("dpo/eval_loss", float("nan")),
                    metrics.get("dpo/eval_accuracy", float("nan")),
                    metrics.get("dpo/eval_reward_margin", float("nan")))
    runlog.log_metrics(record, step=0)
    return failures


async def _step0_checks(args, training_client, groups, step_metrics, *, loss_cfg, sdk,
                        watchdog) -> list[str]:
    """Run the first trained step's checks, add their ``check/*`` metrics, and return failure messages."""
    failures: list[str] = []
    loss = step_metrics[LOSS_METRIC]
    if expects_ln2_at_start(args.reference_free, args.sft_weight):
        step_metrics["check/initial_loss_gap_from_ln2"] = initial_loss_gap(loss)
        message = check_initial_loss(loss, args.initial_loss_tolerance)
        if message:
            failures.append(message)
            logger.warning(message)
    if args.check_first_step:
        after = (await _forward_metrics(training_client, groups, loss_cfg=loss_cfg, sdk=sdk,
                                        watchdog=watchdog, what="first-step check forward")
                 ).get(LOSS_METRIC)
        if after is None:
            logger.warning("First-step check: forward returned no '%s'; skipped.", LOSS_METRIC)
        else:
            step_metrics["check/first_step_loss_after_update"] = after
            step_metrics["check/first_step_improvement"] = loss - after
            message = check_first_step_improvement(loss, after, args.min_first_step_improvement)
            if message:
                failures.append(message)
                logger.warning(message)
    return failures


# === Run ===


def _model_label(base_model_arn) -> str:
    parts = str(base_model_arn).split("/")
    return parts[-2] if len(parts) >= 2 else str(base_model_arn)


async def run_async(args, *, train_batches=None, eval_batches=None) -> None:
    """Drive one full DPO run from a parsed/constructed ``args`` object.

    ``train_batches`` / ``eval_batches`` bypass dataset loading: a ready list
    of :class:`~training_sessions_cookbook.preference.dpo_data.DpoPair`
    batches, or a callable ``(tokenizer) -> batches`` (the service tokenizer
    only exists once the session opens).

    The SDK and the loss settings are checked before a session is opened, so
    a missing SDK feature or a bad flag costs no session time.
    """
    setup_console_logging()
    sdk = _resolve_sdk()
    validate_loss_settings(args.beta, args.label_smoothing, args.sft_weight)
    session_name = args.training_session_name or f"dpo-{int(time.time())}"

    with RunLog.open(session_name, config=vars(args), output_dir=args.log_path,
                     file_logging=True) as runlog:
        print_run_banner("DPO preference training run", {
            "training_session_name": session_name,
            "model": _model_label(args.base_model_arn),
            "dataset_path": args.dataset_path,
            "batch_size": args.batch_size,
            "beta": args.beta,
            "reference_free": args.reference_free,
            "learning_rate": args.learning_rate,
            "max_steps": args.max_steps if args.max_steps is not None else "one epoch",
            "run_folder": runlog.run_folder,
        })

        resume_record = None
        if args.resume:
            if not args.log_path:
                raise SystemExit("--resume requires --log_path of the interrupted run")
            resume_record = checkpoint_utils.get_last_checkpoint(runlog.run_folder)
            if resume_record is None:
                logger.info("--resume: no checkpoint found; starting fresh")
            elif not args.reference_free and not os.path.exists(
                    _reference_cache_path(runlog.run_folder)):
                # Checked before a session opens: without the cache the run can't continue.
                raise SystemExit(_missing_cache_message(_reference_cache_path(runlog.run_folder)))

        svc, training_client, tokenizer = await asyncio.to_thread(
            open_session,
            session_name=session_name,
            base_model_arn=args.base_model_arn,
            model_package_group_arn=args.model_package_group_arn,
            role_arn=args.role_arn,
            output_s3_path=args.output_s3_path,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            region=args.region,
            load_state_arn=resume_record.state_path if resume_record else None,
        )
        runlog.set_tags({"training_session_name": training_client.training_session_name})
        watchdog = SessionWatchdog(svc, training_client.training_session_name)
        try:
            await _train(args, runlog, svc, training_client, tokenizer, sdk=sdk,
                         resume_record=resume_record, train_batches=train_batches,
                         eval_batches=eval_batches, watchdog=watchdog)
        except BaseException:
            try:
                training_client.stop()
                logger.info("Session stopped after failure: %s", session_name)
            except Exception as exc:
                logger.warning("Failed to stop session %s: %r", session_name, exc)
            raise
        finally:
            watchdog.stop()


async def _train(args, runlog, svc, training_client, tokenizer, *, sdk,
                 resume_record=None, train_batches=None, eval_batches=None, watchdog=None):
    if watchdog is None:
        watchdog = NullWatchdog()
    loss_cfg = loss_fn_config(args.beta, args.label_smoothing, args.reference_free, args.sft_weight)

    # --- Dataset --------------------------------------------------------
    data_dropped: Counter = Counter()
    if callable(train_batches):
        train_batches = train_batches(tokenizer)
    if train_batches is None:
        logger.info("Loading preference dataset from %s", args.dataset_path)
        train_batches, data_dropped = build_dpo_batches(
            args.dataset_path, tokenizer, batch_size=args.batch_size,
            max_length=args.max_length, split="train", train_split=args.train_split,
            eval_split=args.eval_split, eval_size=args.eval_size, eval_ratio=args.eval_ratio,
            max_rows=args.max_rows, row_token_limit=args.packed_row_token_limit,
            revision=args.dataset_revision,
        )
    n_batches = len(train_batches)
    if n_batches == 0:
        raise SystemExit(
            "No training batches were produced. Check --dataset_path, the "
            "prompt/chosen/rejected columns and --max_length."
        )

    # --- Step budget ----------------------------------------------------
    total_steps = n_batches * args.num_epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    used_batches = train_batches[:min(n_batches, total_steps)]

    if (resume_record is not None and resume_record.final and resume_record.step is not None
            and int(resume_record.step) + 1 >= total_steps):
        # A finished run with no steps left: don't save a second final checkpoint.
        # With a higher --num_epochs there are steps left, and the run continues.
        logger.info("--resume: the final checkpoint is at step %d of %d, so the run already "
                    "finished; nothing to train", int(resume_record.step) + 1, total_steps)
        svc.delete_session(training_client.training_session_name, stop_if_active=True)
        return

    if callable(eval_batches):
        eval_batches = eval_batches(tokenizer)
    if eval_batches is None:
        eval_batches = []
        if args.eval_every > 0:
            eval_batches, _ = build_dpo_batches(
                args.dataset_path, tokenizer, batch_size=args.batch_size,
                max_length=args.max_length, split="eval", train_split=args.train_split,
                eval_split=args.eval_split, eval_size=args.eval_size, eval_ratio=args.eval_ratio,
                row_token_limit=args.packed_row_token_limit, revision=args.dataset_revision,
            )
    logger.info("Dataset: %d train batches of up to %d pairs, %d eval batches",
                n_batches, args.batch_size, len(eval_batches))

    # --- Reference log-probs, on the trainer, before its first update ----
    train_refs = eval_refs = None
    if not args.reference_free:
        train_refs, eval_refs = await prepare_reference(
            args, training_client, tokenizer, sdk=sdk, used_batches=used_batches,
            eval_batches=eval_batches, run_folder=runlog.run_folder,
            resuming=resume_record is not None, watchdog=watchdog)

    logger.info("Training for %d steps (lr=%s, schedule=%s, beta=%s)",
                total_steps, args.learning_rate, args.lr_schedule, args.beta)
    ckpt = checkpoint_utils.CheckpointManager(
        training_client, svc, runlog.run_folder, watchdog=watchdog,
        save_every=args.save_every, ttl_seconds=args.checkpoint_ttl_seconds,
        rolling_save_every=args.rolling_save_every,
    )

    step = 0
    if resume_record is not None and resume_record.step is not None:
        step = int(resume_record.step) + 1
        logger.info("Resumed from %r; continuing at step %d", resume_record.name, step)

    # A new run's first training step is still at the reference; a resumed run's isn't.
    fresh_start = resume_record is None
    baseline_logged = False
    if fresh_start and eval_batches and args.eval_every > 0 and args.eval_at_start:
        failures = await _baseline_eval(args, runlog, training_client, eval_batches, eval_refs,
                                        loss_cfg=loss_cfg, sdk=sdk, watchdog=watchdog)
        baseline_logged = True
        if failures and args.strict_checks:
            raise SystemExit("--strict_checks: " + " ".join(failures))
    step0_checks_pending = fresh_start

    for epoch in range(args.num_epochs):
        for batch_idx in range(n_batches):
            if epoch * n_batches + batch_idx < step:
                continue
            if step >= total_steps:
                break

            t0 = time.time()
            lr = learning_rate(args.learning_rate, step, total_steps=total_steps,
                               schedule=args.lr_schedule, warmup_steps=args.warmup_steps)
            groups, counts = pack_groups(
                train_batches[batch_idx], None if train_refs is None else train_refs[batch_idx])
            if not groups:
                logger.warning("Step %d: no pair of batch %d can be sent; skipping it", step, batch_idx)
                step += 1
                continue

            adam = sdk.AdamParams(learning_rate=lr, beta1=args.adam_beta1,
                                  beta2=args.adam_beta2, eps=args.adam_eps)
            step_metrics = await _dpo_step(training_client, groups, loss_cfg=loss_cfg,
                                           adam_params=adam, sdk=sdk, watchdog=watchdog)

            failures: list[str] = []
            if step0_checks_pending:
                # The first step that trains, not step 0: a skipped batch 0 must not skip the checks.
                step0_checks_pending = False
                failures = await _step0_checks(args, training_client, groups, step_metrics,
                                               loss_cfg=loss_cfg, sdk=sdk, watchdog=watchdog)
                step_metrics.update({f"data/dropped/{k}": v for k, v in sorted(data_dropped.items())})

            elapsed = time.time() - t0
            # Identity keys first so metrics.jsonl records read step-first.
            metrics = {
                "step": step,
                "epoch": epoch,
                "progress": (step + 1) / total_steps,
                **step_metrics,
                **counts,
                "config/learning_rate": lr,
                "time/step_total_seconds": round(elapsed, 2),
            }
            logger.info(
                "step=%d/%d epoch=%d dpo/loss=%.4f accuracy=%.3f reward_margin=%.4f lr=%.2e time=%.1fs",
                step + 1, total_steps, epoch, metrics.get("dpo/loss", float("nan")),
                metrics.get("dpo/accuracy", float("nan")),
                metrics.get("dpo/reward_margin", float("nan")), lr, elapsed,
            )

            if (eval_batches and args.eval_every > 0 and step % args.eval_every == 0
                    and not (step == 0 and baseline_logged)):
                eval_metrics = await _evaluate(training_client, eval_batches, eval_refs,
                                               loss_cfg=loss_cfg, sdk=sdk, watchdog=watchdog)
                metrics.update(eval_metrics)
                if eval_metrics:
                    logger.info("  eval loss=%.4f accuracy=%.3f reward_margin=%.4f",
                                eval_metrics.get("dpo/eval_loss", float("nan")),
                                eval_metrics.get("dpo/eval_accuracy", float("nan")),
                                eval_metrics.get("dpo/eval_reward_margin", float("nan")))

            runlog.log_metrics(metrics, step=step)
            display_step = step + 1
            if args.log_every > 0 and (display_step % args.log_every == 0 or display_step == total_steps):
                print_kv_table(f"Step {display_step} metrics", format_metric_values(metrics))
            if failures and args.strict_checks:
                raise SystemExit("--strict_checks: " + " ".join(failures))

            saved = await ckpt.maybe_save_async(step, {"step": step, "epoch": epoch})
            if saved:
                runlog.log_checkpoint(step, saved.get("sampler_path"))
            step += 1

    logger.info("Saving final checkpoint...")
    final_paths = await ckpt.save_final_async({"step": max(step - 1, 0)})
    runlog.log_checkpoint("final", final_paths.get("sampler_path"))
    logger.info("Final checkpoint: %s", final_paths)
    svc.delete_session(training_client.training_session_name, stop_if_active=True)
    logger.info("Training complete. %d steps. Metrics: %s", step, runlog.metrics_path)


def run(args, *, train_batches=None, eval_batches=None) -> None:
    """Synchronous wrapper around :func:`run_async` for scripts and the CLI."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "run() cannot be called from a running event loop (e.g. a Jupyter "
            "notebook). Use `await run_async(...)` instead."
        )
    asyncio.run(run_async(args, train_batches=train_batches, eval_batches=eval_batches))


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
