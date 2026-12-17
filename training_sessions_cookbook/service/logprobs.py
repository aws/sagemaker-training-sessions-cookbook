"""Per-token log-probs out of a ``forward`` result, one row per datum.

The service returns a ``forward`` call's per-token log-probs as one flat array:
for each datum, in the order they were sent, ``len(model_input) + 1`` values,
where value ``j`` is the log-prob of ``target_tokens[j]`` and the last value is
padding. When the SDK splits a large call into several requests,
``loss_fn_outputs`` has one entry per request, in order.

:func:`forward_logprob_rows` accepts only that layout. A total that doesn't
match is refused rather than guessed, because a guess that is off by one value
per datum attaches each datum's log-probs to its neighbour.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["forward_logprob_rows"]


def _entry_logprobs(entry: Any) -> list[Any]:
    """The ``logprobs`` values of one ``loss_fn_outputs`` entry (a list or tensor dict)."""
    values = entry.get("logprobs") if isinstance(entry, Mapping) else None
    if values is None:
        keys = sorted(entry) if isinstance(entry, Mapping) else type(entry).__name__
        raise RuntimeError(
            "The forward returned no per-token 'logprobs' "
            f"(loss_fn_outputs entry: {keys}). The recipe needs a service whose "
            "forward returns them."
        )
    if isinstance(values, Mapping):
        values = values.get("data", [])
    return list(values)


def forward_logprob_rows(
    loss_fn_outputs: Any, input_lengths: Sequence[int]
) -> list[list[Any]]:
    """Split a ``forward`` result's log-probs into one row per datum, in request order.

    Every entry of ``loss_fn_outputs`` is joined in order first, then each
    datum takes ``len(model_input) + 1`` values and keeps the first
    ``len(model_input)``.

    Raises ``RuntimeError`` when the total isn't ``sum(len(model_input) + 1)``:
    the rows then can't be matched to the datums.
    """
    if isinstance(loss_fn_outputs, Mapping):
        entries = [loss_fn_outputs]
    else:
        entries = list(loss_fn_outputs or [])
    flat: list[Any] = []
    for entry in entries:
        flat.extend(_entry_logprobs(entry))
    need = sum(int(n) + 1 for n in input_lengths)
    if len(flat) != need:
        raise RuntimeError(
            f"The forward returned {len(flat)} log-probs for {len(input_lengths)} "
            f"datums that need {need} (len(model_input) + 1 each, in request order). "
            "The recipe needs a service whose forward returns one row per datum, in the "
            "order sent."
        )
    rows: list[list[Any]] = []
    offset = 0
    for n in input_lengths:
        rows.append(flat[offset:offset + int(n)])
        offset += int(n) + 1
    return rows
