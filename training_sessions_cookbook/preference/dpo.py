"""Pure DPO helpers for the server-side ``dpo_sigmoid`` loss (no SDK import).

The service computes the DPO loss itself when a training call names
``loss_fn="dpo_sigmoid"``. It takes **one datum per preference pair**: the
chosen side (prompt + chosen reply, shifted on its own) followed by the
rejected side (prompt + rejected reply, shifted on its own). With prompt
``1 2 3``, chosen reply ``11 12`` and rejected reply ``21 22 23``::

    model_input          1 2 3 11  | 1 2 3 21 22
    target_tokens        2 3 11 12 | 2 3 21 22 23
    weights              0 0 1  1  | 0 0 1  1  1
    dpo_boundary_offset  [4]

``dpo_boundary_offset`` (int64, shape [1]) is the chosen side's
``model_input`` length. ``ref_log_prob`` (float32) holds the reference
model's log-prob of every target token, and is left out of a reference-free
run.

The reference log-probs come from the trainer itself, before its first update:
a ``forward`` with ``loss_fn="dpo_sigmoid"`` and ``reference_free=True`` on the
same packed pairs returns each target token's log-prob
(:func:`~training_sessions_cookbook.service.logprobs.forward_logprob_rows`,
:func:`pair_reference`).

One malformed pair makes the service refuse the whole request, so the client
drops pairs it would refuse (:func:`pair_drop_reason`) and checks the reference
values (:func:`pair_reference`) before sending anything.
"""

from __future__ import annotations

import math
import numbers
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from training_sessions_cookbook.service import tensordata

DPO_LOSS_FN = "dpo_sigmoid"
BOUNDARY_KEY = "dpo_boundary_offset"
REF_KEY = "ref_log_prob"
# The service refuses a reference log-prob above this at a trained position: a
# log-prob is at most 0, and the margin leaves room for float32 rounding.
REF_LOG_PROB_MAX = 1e-4
LOSS_METRIC = "dpo/loss"
LN2 = math.log(2.0)
# The largest finite float32. The service checks reference values as float32.
FLOAT32_MAX = 3.4028234663852886e38


@dataclass(frozen=True)
class Side:
    """One side of a pair in the shifted layout: ``model_input``, targets, weights.

    For ``full = prompt + reply``: ``tokens = full[:-1]``, ``targets =
    full[1:]``, and ``weights`` is 0 over the ``len(prompt) - 1`` prompt
    targets and 1 over the reply targets.
    """

    tokens: list[int]
    targets: list[int]
    weights: list[float]


def side_slice(prompt_tokens: Sequence[int], reply_tokens: Sequence[int]) -> Side:
    """Shift ``prompt + reply`` into a :class:`Side`."""
    p, c = len(prompt_tokens), len(reply_tokens)
    if p < 1 or c < 1:
        raise ValueError(f"need prompt>=1 and reply>=1 tokens (got {p}, {c})")
    full = [int(t) for t in prompt_tokens] + [int(t) for t in reply_tokens]
    return Side(tokens=full[:-1], targets=full[1:], weights=[0.0] * (p - 1) + [1.0] * c)


def packed_row_tokens(chosen: Side, rejected: Side) -> int:
    """The packed pair's row length on the service: ``len(model_input) + 1``."""
    return len(chosen.tokens) + len(rejected.tokens) + 1


# === Drop rules ======================================================


def _first_trained(weights: Sequence[float]) -> int | None:
    return next((j for j, w in enumerate(weights) if w != 0), None)


def pair_drop_reason(
    chosen: Side, rejected: Side, row_token_limit: int | None = None
) -> str | None:
    """Why the service would refuse this pair, or ``None`` when it would accept it.

    The rules a dataset can break: weights finite and >= 0; at least one
    trained token on each side; both sides share the tokens up to and including
    each side's first trained position (the same prompt); and, when
    ``row_token_limit`` is set, the packed row fits it. The reference values are
    checked separately, after scoring, by :func:`pair_reference`.
    """
    for side in (chosen, rejected):
        if not len(side.tokens) == len(side.targets) == len(side.weights):
            raise ValueError(
                f"a side has {len(side.tokens)} input tokens, {len(side.targets)} targets "
                f"and {len(side.weights)} weights; they must be equal"
            )
    if not all(math.isfinite(w) and w >= 0 for w in chosen.weights + rejected.weights):
        return "bad_weight"
    c_first, r_first = _first_trained(chosen.weights), _first_trained(rejected.weights)
    if c_first is None:
        return "no_trained_chosen_token"
    if r_first is None:
        return "no_trained_rejected_token"
    if chosen.tokens[: c_first + 1] != rejected.tokens[: r_first + 1]:
        return "prompt_mismatch"
    if row_token_limit is not None and packed_row_tokens(chosen, rejected) > row_token_limit:
        return "row_too_long"
    return None


def filter_pairs(pairs: Sequence, row_token_limit: int | None = None, *, sides=None):
    """Keep the pairs the service would accept; count the others by reason.

    ``sides`` maps an item of ``pairs`` to its ``(chosen, rejected)`` sides; by
    default each item already is that tuple. Returns ``(kept, Counter)``.
    """
    sides = sides or (lambda item: item)
    kept: list = []
    dropped: Counter[str] = Counter()
    for item in pairs:
        reason = pair_drop_reason(*sides(item), row_token_limit)
        if reason is None:
            kept.append(item)
        else:
            dropped[reason] += 1
    return kept, dropped


# === Reference log-probs =============================================
#
# Why a dpo_sigmoid forward and not a cross_entropy one: the DPO forward scores
# each side of the packed row on its own, so the rejected reply's log-probs are
# conditioned on the prompt alone. A cross_entropy forward of the same row would
# score the rejected side with the chosen side in its context, and nothing
# downstream would notice the wrong values.


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _side_reference(values: Sequence[Any], weights: Sequence[float]) -> list[float] | None:
    """A side's reference values from its first trained position on, or ``None``.

    A value at a weight-0 position is not read by the loss, so a bad one there
    becomes 0.0. A weighted position needs a value that is finite as a float32,
    and the side's weighted sum must be too, or the service refuses the pair.

    Raises ``RuntimeError`` for a value above :data:`REF_LOG_PROB_MAX` at a
    weighted position. A log-prob is at most 0, so that means the forward's
    output isn't laid out the way the recipe reads it, for every pair: dropping
    the pairs one by one would quietly empty the dataset.
    """
    first = next((j for j, w in enumerate(weights) if w != 0), None)
    if first is None:
        return None
    out: list[float] = []
    total = 0.0
    for value, weight in zip(values[first:], weights[first:]):
        ok = _finite_number(value) and abs(float(value)) <= FLOAT32_MAX
        if weight == 0:
            out.append(float(value) if ok else 0.0)
            continue
        if not ok:
            return None
        if float(value) > REF_LOG_PROB_MAX:
            raise RuntimeError(
                f"The reference forward returned a log-prob of {float(value)!r} at a trained "
                f"position; a log-prob is at most 0 (the service refuses values above "
                f"{REF_LOG_PROB_MAX:g}). The forward's output isn't laid out the way the recipe "
                "reads it, so the run stops rather than train on wrong reference values."
            )
        out.append(float(value))
        total += float(weight) * float(value)
    if not (math.isfinite(total) and abs(total) <= FLOAT32_MAX):
        return None
    return out


def pair_reference(
    row: Sequence[Any], chosen: Side, rejected: Side
) -> tuple[list[float], list[float]] | None:
    """Each side's reference values for one packed pair, from its forward row.

    ``row`` is one entry of
    :func:`~training_sessions_cookbook.service.logprobs.forward_logprob_rows`: one value per target
    of the packed pair, chosen side first. Returns ``(chosen, rejected)``, each
    holding the values from that side's first trained position on (the prompt
    before it is sent as 0.0, see :func:`expand_reference`), or ``None`` when
    the service would refuse the pair's reference. Raises ``RuntimeError`` for a
    positive reference value at a trained position (see :func:`_side_reference`).
    """
    b = len(chosen.targets)
    if len(row) != b + len(rejected.targets):
        raise ValueError(
            f"A forward row of {len(row)} values doesn't match a pair with "
            f"{b} + {len(rejected.targets)} targets."
        )
    c = _side_reference(row[:b], chosen.weights)
    r = _side_reference(row[b:], rejected.weights)
    if c is None or r is None:
        return None
    return c, r


def expand_reference(side: Side, values: Sequence[float]) -> list[float]:
    """A side's full ``ref_log_prob`` row: 0.0 before the stored values."""
    return [0.0] * (len(side.targets) - len(values)) + [float(v) for v in values]


# === Packing =========================================================


def pack_pair(
    chosen: Side,
    rejected: Side,
    chosen_ref: Sequence[float] | None = None,
    rejected_ref: Sequence[float] | None = None,
) -> dict:
    """Pack one pair into the single datum ``loss_fn="dpo_sigmoid"`` takes.

    ``chosen_ref`` / ``rejected_ref`` are each side's per-target reference
    log-probs (:func:`expand_reference`). Pass both, or neither for a
    reference-free run. Every loss input carries an explicit dtype: the service
    refuses a float32 boundary.
    """
    if (chosen_ref is None) != (rejected_ref is None):
        raise ValueError("Pass both chosen_ref and rejected_ref, or neither.")
    loss_inputs = {
        "target_tokens": tensordata([int(t) for t in chosen.targets + rejected.targets], "int64"),
        "weights": tensordata([float(w) for w in chosen.weights + rejected.weights], "float32"),
        BOUNDARY_KEY: tensordata([len(chosen.tokens)], "int64"),
    }
    if chosen_ref is not None and rejected_ref is not None:
        if len(chosen_ref) != len(chosen.targets) or len(rejected_ref) != len(rejected.targets):
            raise ValueError(
                f"Reference lengths {len(chosen_ref)} and {len(rejected_ref)} don't match the "
                f"sides' {len(chosen.targets)} and {len(rejected.targets)} targets."
            )
        loss_inputs[REF_KEY] = tensordata(
            [float(v) for v in chosen_ref] + [float(v) for v in rejected_ref], "float32"
        )
    return {
        "modelInput": {
            "chunks": [{"tokens": list(chosen.tokens) + list(rejected.tokens),
                        "type": "encoded_text"}]
        },
        "lossFnInputs": loss_inputs,
    }


# === Loss config =====================================================


def validate_loss_settings(
    beta: float, label_smoothing: float, sft_weight: float
) -> None:
    """Refuse out-of-range DPO settings before a session is opened.

    The service applies the same ranges; checking here fails a bad flag in
    seconds instead of after session start-up.
    """
    if not (math.isfinite(beta) and beta > 0):
        raise ValueError(f"--beta must be finite and > 0, got {beta!r}")
    if not (0.0 <= label_smoothing < 0.5):
        raise ValueError(f"--label_smoothing must be in [0, 0.5), got {label_smoothing!r}")
    if not (math.isfinite(sft_weight) and sft_weight >= 0):
        raise ValueError(f"--sft_weight must be finite and >= 0, got {sft_weight!r}")


def loss_fn_config(
    beta: float, label_smoothing: float, reference_free: bool, sft_weight: float
) -> dict[str, Any]:
    """The ``loss_fn_config`` of every ``dpo_sigmoid`` call; the service refuses other keys."""
    return {
        "beta": float(beta),
        "label_smoothing": float(label_smoothing),
        "reference_free": bool(reference_free),
        "sft_weight": float(sft_weight),
    }


# === Metrics =========================================================


def dpo_metrics(metrics: Mapping[str, Any] | None) -> dict[str, float]:
    """The numeric ``dpo/*`` entries of a ``forward`` / ``forward_backward`` result."""
    out: dict[str, float] = {}
    for key, value in (metrics or {}).items():
        if str(key).startswith("dpo/") and _finite_number(value):
            out[str(key)] = float(value)
    return out


def other_metrics(metrics: Mapping[str, Any] | None) -> dict[str, float]:
    """The numeric non-``dpo/*`` entries of a result (throughput, grad norm, ...)."""
    out: dict[str, float] = {}
    for key, value in (metrics or {}).items():
        if not str(key).startswith("dpo/") and _finite_number(value):
            out[str(key)] = float(value)
    return out


def weighted_mean_metrics(parts: Sequence[tuple[Mapping[str, float], int]]) -> dict[str, float]:
    """Pair-weighted mean of per-call ``dpo/*`` metrics; ``dpo/num_pairs`` is summed.

    Each call reports its metrics as a mean over its own pairs, so combining
    several calls (eval batches) weights each by its pair count. ``parts`` is
    ``[(metrics, num_pairs), ...]`` with the client's own pair counts.
    """
    total = sum(n for _, n in parts)
    if total == 0:
        return {}
    keys = sorted({k for m, _ in parts for k in m if k != "dpo/num_pairs"})
    out: dict[str, float] = {}
    for key in keys:
        weighted = [(m[key], n) for m, n in parts if key in m]
        weight = sum(n for _, n in weighted)
        if weight:
            out[key] = sum(v * n for v, n in weighted) / weight
    out["dpo/num_pairs"] = float(total)
    return out


# Counts each request reports for its own part of the call, so a call's total is their sum.
SUMMED_METRICS = frozenset({"global_token_num"})


def combine_request_metrics(
    parts: Sequence[tuple[Mapping[str, Any] | None, int]],
) -> tuple[dict[str, float], dict[str, float]]:
    """``(dpo/* metrics, other metrics)`` of one call the recipe sent as several requests.

    ``parts`` is ``[(metrics, num_pairs), ...]`` in request order, with the
    client's own pair counts. One part is returned as it is. For several,
    ``dpo/*`` are pair-weighted means (``dpo/num_pairs`` summed, see
    :func:`weighted_mean_metrics`); of the others, a ``grad_norm`` comes from the
    last request, :data:`SUMMED_METRICS` are summed and the rest are
    pair-weighted means, as the SDK combines a call it splits itself.
    """
    if len(parts) == 1:
        metrics = parts[0][0]
        return dpo_metrics(metrics), other_metrics(metrics)
    dpo = weighted_mean_metrics([(dpo_metrics(m), n) for m, n in parts])
    per_request = [(other_metrics(m), n) for m, n in parts]
    others: dict[str, float] = {}
    for key in dict.fromkeys(k for m, _ in per_request for k in m):
        present = [(m[key], n) for m, n in per_request if key in m]
        if key.endswith("grad_norm"):
            if key in per_request[-1][0]:
                others[key] = per_request[-1][0][key]
        elif key in SUMMED_METRICS:
            others[key] = sum(v for v, _ in present)
        else:
            weight = sum(n for _, n in present)
            others[key] = sum(v * n for v, n in present) / weight if weight else present[-1][0]
    return dpo, others


# === Checks before the first update =================================


def expects_ln2_at_start(reference_free: bool, sft_weight: float) -> bool:
    """A loss before the first update is ln 2 only with a reference model and no SFT term."""
    return not reference_free and sft_weight == 0


def initial_loss_gap(loss: float) -> float:
    """``|loss - ln 2|``, logged as ``check/initial_loss_gap_from_ln2``."""
    return abs(float(loss) - LN2)


def check_initial_loss(
    loss: float,
    tolerance: float,
    *,
    what: str = f"First trained step check: {LOSS_METRIC}",
    flag: str = "--initial_loss_tolerance",
) -> str | None:
    """A message when a loss before the first update is more than ``tolerance`` from ln 2, else ``None``.

    Before the first update the policy equals the reference, so each pair's
    margin is 0 and its loss is ``-(1 - s) log sigmoid(0) - s log sigmoid(0) =
    ln 2`` for any label smoothing ``s``. The reference comes from the same
    trainer, so the gap is numerical noise only; ``tolerance`` allows for it. A
    larger gap means the reference rows were matched to the wrong pairs, or
    don't come from the starting weights. ``what`` and ``flag`` name the loss
    and its tolerance flag in the message.
    """
    gap = initial_loss_gap(loss)
    if gap <= tolerance:
        return None
    return (
        f"{what}={loss:.6f} is {gap:.6f} from ln 2 = {LN2:.6f}, more "
        f"than {flag}={tolerance}. The policy and the reference "
        f"disagree before the first update: check the reference model and the chat renderer."
    )


def check_first_step_improvement(before: float, after: float, min_improvement: float) -> str | None:
    """A message when the first trained step's update did not lower the loss on its batch, else ``None``."""
    if before - after >= min_improvement:
        return None
    return (
        f"First-step check: {LOSS_METRIC} on the first trained step's batch went from {before:.6f} to "
        f"{after:.6f} after one update, a drop of {before - after:.6f}, less than "
        f"--min_first_step_improvement={min_improvement}."
    )
