"""Prompt top-K log-probs: one request, one aligned table, a few distribution helpers.

Distillation recipes today score a sequence with ``compute_logprobs``, which
returns the logprob of the prompt token ids provided in input. Top-K
returns the model's K most likely next tokens at every position, so you can see
how a teacher or a student spreads its probability, not only whether it agreed
with one token.

Prompt top-K comes from ``sample``: send the whole sequence as the prompt with
``include_prompt_logprobs=True, topk_prompt_logprobs=K`` and read
``topk_prompt_logprobs`` from the response. The prompt is scored in the same
prefill as the generation, so the generated tokens are a by-product to keep as
short as the service allows (``max_tokens`` has a minimum of
:data:`SERVICE_MIN_MAX_TOKENS` today).

:func:`prompt_topk_async` makes one such request and returns N rows aligned with
the N tokens: ``rows[i]`` is the distribution the model predicted for
``tokens[i]`` given ``tokens[:i]``, and ``rows[0]`` is ``None`` (nothing precedes
the first token). That is the layout ``compute_logprobs`` already uses; the
``sample`` response omits position 0, so its N-1 rows are shifted by one here.
Rows of N are accepted too, so the helper does not depend on which layout a
client returns.

Two service rules this module enforces up front, as the service errors for them: ``topk_prompt_logprobs`` is ignored unless
``include_prompt_logprobs`` is set (so this helper always sets it), and K must
be at most :data:`MAX_TOPK`.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

MAX_TOPK = 20
"""Largest K the service accepts for ``topk_prompt_logprobs``."""

SERVICE_MIN_MAX_TOKENS = 512
"""Smallest ``max_tokens`` the service accepts for ``sample`` today."""

PADDING_LOGPROB = -1000.0
"""Log-probs at or below this are a placeholder for "not scored", not a probability.

A position the engine could not score comes back with a large finite negative
value (-9999) instead of ``None``. It passes ``isfinite`` checks, and
``exp(-9999)`` is 0, so left in place it would silently read as "impossible
token" (a huge advantage) or contribute nothing to a KL sum (a KL of 0). Such
positions are returned as ``None`` here and counted in
:attr:`PromptTopK.unscored`.
"""

TopKRow = Optional[list[tuple[int, float]]]


@dataclass
class PromptTopK:
    """Aligned per-position results for one sequence of N tokens.

    ``logprobs[i]`` is the log-prob of the actual token ``tokens[i]`` and
    ``topk[i]`` the K most likely tokens at that position, highest first, as
    ``(token_id, logprob)`` pairs. Both are ``None`` at position 0.
    """

    logprobs: list[Optional[float]]
    topk: list[TopKRow]
    k: int
    unscored: int = 0
    """Positions after the first that came back without a usable score (placeholder values)."""


def check_k(k: int) -> int:
    """Return ``k`` as an int, or raise if the service would reject it."""
    k = int(k)
    if not 1 <= k <= MAX_TOPK:
        raise ValueError(f"topk_prompt_logprobs must be in [1, {MAX_TOPK}], got {k}")
    return k


def entry(e: Any) -> tuple[int, float]:
    """One top-K entry as ``(token_id, logprob)``.

    Accepts the SDK's ``TokenLogprob``, its wire form (``{"tokenId", "logprob"}``)
    and plain pairs, so callers and tests can pass whichever they have.
    """
    if isinstance(e, (tuple, list)):
        return int(e[0]), float(e[1])
    if isinstance(e, dict):
        return int(e.get("token_id", e.get("tokenId"))), float(e["logprob"])
    return int(e.token_id), float(e.logprob)


def align_rows(rows: Optional[Sequence[Any]], n_tokens: int, *, field: str) -> list[Any]:
    """Return ``n_tokens`` rows with ``None`` at position 0 (accepts N or N-1 rows)."""
    if rows is None:
        raise ValueError(f"no {field} in the response: the request was ignored "
                         "(topk_prompt_logprobs needs include_prompt_logprobs=True)")
    rows = list(rows)
    if len(rows) == n_tokens:
        return [None] + rows[1:]
    if len(rows) == n_tokens - 1:
        return [None] + rows
    raise ValueError(f"{field}: got {len(rows)} rows for a {n_tokens}-token sequence (expected N or N-1)")


def _score(x: Any) -> Optional[float]:
    if x is None:
        return None
    x = float(x)
    return None if x <= PADDING_LOGPROB else x


def parse_prompt_topk(response: Any, n_tokens: int, k: int) -> PromptTopK:
    """Aligned :class:`PromptTopK` from a ``SampleResponse``.

    Placeholder values (see :data:`PADDING_LOGPROB`) mark positions the service
    could not score. In ``logprobs`` a placeholder becomes ``None``; in a top-K
    row, entries holding one are dropped, and a row left empty becomes ``None``.

    Example, tokens ``[A, B, C]`` and K=2. The service returns N-1 rows::

        prompt_logprobs      = [-0.1, -9999]
        topk_prompt_logprobs = [[(B, -0.1), (X, -2.5)], [(C, -9999), (Y, -9999)]]

    and this returns N rows, aligned with the tokens::

        logprobs = [None, -0.1, None]
        topk     = [None, [(B, -0.1), (X, -2.5)], None]
        unscored = 1    # position 2 (token C) could not be scored
    """
    lps = align_rows(getattr(response, "prompt_logprobs", None), n_tokens, field="prompt_logprobs")
    raw = align_rows(getattr(response, "topk_prompt_logprobs", None), n_tokens, field="topk_prompt_logprobs")
    logprobs: list[Optional[float]] = [None] + [_score(x) for x in lps[1:]]
    topk: list[TopKRow] = [None]
    for row in raw[1:]:
        kept = [p for p in (entry(e) for e in row or []) if p[1] > PADDING_LOGPROB]
        topk.append(sorted(kept, key=lambda p: -p[1]) or None)
    unscored = sum(1 for i in range(1, n_tokens) if logprobs[i] is None or topk[i] is None)
    return PromptTopK(logprobs=logprobs, topk=topk, k=k, unscored=unscored)


async def prompt_topk_async(client: Any, prompt: Any, n_tokens: int, k: int, sampling_params: Any) -> PromptTopK:
    """Score ``prompt`` (``n_tokens`` long) and return its aligned prompt top-K.

    ``client`` is a ``SamplingClient`` (base model or a saved checkpoint);
    ``prompt`` is what its ``sample`` accepts, e.g. a list of token IDs.
    ``sampling_params`` should ask for as few new tokens as allowed
    (:data:`SERVICE_MIN_MAX_TOKENS` today) at temperature 1.0, so the scored
    distribution is the model's own.
    """
    k = check_k(k)
    out = client.sample_async(prompt=prompt, num_samples=1, sampling_params=sampling_params,
                              include_prompt_logprobs=True, topk_prompt_logprobs=k)
    if inspect.isawaitable(out):
        out = await out
    if hasattr(out, "result_async"):
        out = await out.result_async()
    return parse_prompt_topk(out, n_tokens, k)


# --- distribution helpers ---------------------------------------------------------------------


def topk_mass(row: TopKRow) -> float:
    """Probability mass the K entries cover.

    Near 1.0 means the rest of the vocabulary is negligible at that position, so
    anything computed from the K entries is close to the full-distribution value.
    """
    return sum(math.exp(lp) for _, lp in row) if row else 0.0


def topk_overlap(a: TopKRow, b: TopKRow) -> float:
    """Fraction of token IDs two top-K sets share (|a ∩ b| / max(|a|, |b|))."""
    if not a or not b:
        return 0.0
    return len({t for t, _ in a} & {t for t, _ in b}) / max(len(a), len(b))


def reverse_kl_over_student_topk(student: TopKRow, teacher: TopKRow) -> Optional[float]:
    """Estimate KL(student || teacher) at one position from the two top-K rows.

    This is the quantity on-policy distillation minimizes, computed over the
    student's K candidates instead of the one token it sampled. A candidate the
    teacher did not rank in its own top-K gets the teacher's K-th log-prob, an
    upper bound on its true log-prob, so the estimate is a lower bound when the
    two sets differ. The student's mass outside its top-K is left out (see
    :func:`topk_mass`).
    """
    if not student or not teacher:
        return None
    t = dict(teacher)
    floor = min(t.values())
    return sum(math.exp(lp) * (lp - t.get(tok, floor)) for tok, lp in student)


__all__ = [
    "MAX_TOPK", "SERVICE_MIN_MAX_TOKENS", "PADDING_LOGPROB", "PromptTopK", "check_k", "entry", "align_rows",
    "parse_prompt_topk", "prompt_topk_async", "topk_mass", "topk_overlap", "reverse_kl_over_student_topk",
]
