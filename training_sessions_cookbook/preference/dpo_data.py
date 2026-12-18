"""Data loading and pair shaping for DPO preference training.

DPO consumes **paired** preferences: each row holds a prompt, a *chosen* reply
and a *rejected* reply. Three row shapes load:

* **Message lists** (``HuggingFaceH4/ultrafeedback_binarized``): ``chosen`` and
  ``rejected`` are whole conversations ending in the assistant reply; the
  shared context before the last reply is the prompt.
* **Flat strings** (local JSONL): ``prompt``, ``chosen`` and ``rejected`` are
  strings (or ``prompt`` is a message list).
* **Human/Assistant transcripts** (``Anthropic/hh-rlhf``): ``chosen`` and
  ``rejected`` are ``"\\n\\nHuman: ...\\n\\nAssistant: ..."`` strings with no
  ``prompt`` column; the turns before the last reply are the prompt.

Each pair is rendered with the same qwen3 chat layout the KTO and SFT recipes
use (:func:`render_pair`) into one shared prompt and two replies, shifted into
two :class:`~.dpo.Side` objects, and dropped when the service would refuse it
(:func:`~.dpo.pair_drop_reason`) or when a side exceeds ``max_length``.
"""

from __future__ import annotations

import logging
import os
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from training_sessions_cookbook.service import read_jsonl

from .data import render_prompt_completion
from .dpo import Side, filter_pairs, side_slice

logger = logging.getLogger(__name__)

# Split names of the datasets the README documents; explicit flags win.
KNOWN_SPLITS: dict[str, tuple[str, str]] = {
    "HuggingFaceH4/ultrafeedback_binarized": ("train_prefs", "test_prefs"),
    "Anthropic/hh-rlhf": ("train", "test"),
}


# === Rows ============================================================


def parse_hh_transcript(text: str) -> list[dict]:
    """Split a ``"\\n\\nHuman: ...\\n\\nAssistant: ..."`` transcript into messages."""
    markers = {"\n\nHuman:": "user", "\n\nAssistant:": "assistant"}
    messages: list[dict] = []
    rest = text if text.startswith("\n\n") else "\n\n" + text
    while rest:
        hits = [(rest.find(m), m) for m in markers if rest.find(m) != -1]
        if not hits:
            break
        start, marker = min(hits)
        rest = rest[start + len(marker):]
        nxt = [rest.find(m) for m in markers if rest.find(m) != -1]
        end = min(nxt) if nxt else len(rest)
        messages.append({"role": markers[marker], "content": rest[:end].strip()})
        rest = rest[end:]
    return messages


def _as_messages(value, role: str) -> list[dict]:
    if isinstance(value, str):
        return [{"role": role, "content": value}]
    if isinstance(value, list):
        return [dict(m) for m in value]
    raise ValueError(f"Unsupported {role} field type: {type(value)!r}")


def _split_conversation(value) -> tuple[list[dict], str]:
    """``(context, final assistant reply)`` of a chosen/rejected message list."""
    messages = _as_messages(value, "assistant")
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("a chosen/rejected conversation must end with an assistant message")
    reply = messages[-1].get("content", "")
    if not isinstance(reply, str):
        raise ValueError("Only string message content is supported")
    return messages[:-1], reply


def row_to_pair(row: Mapping) -> tuple[list[dict], str, str]:
    """``(prompt_messages, chosen_reply, rejected_reply)`` for one dataset row.

    Raises ``ValueError`` for a row with no usable pair: missing keys, a
    conversation not ending in an assistant reply, or chosen and rejected
    conversations whose context differs.
    """
    if "chosen" not in row or "rejected" not in row:
        raise ValueError("row has no chosen/rejected columns")
    chosen, rejected = row["chosen"], row["rejected"]
    if "prompt" not in row and isinstance(chosen, str) and isinstance(rejected, str):
        chosen, rejected = parse_hh_transcript(chosen), parse_hh_transcript(rejected)
    c_context, c_reply = _split_conversation(chosen)
    r_context, r_reply = _split_conversation(rejected)
    if c_context != r_context:
        raise ValueError("chosen and rejected conversations have different contexts")
    if c_context:
        prompt = c_context
    elif "prompt" in row:
        prompt = _as_messages(row["prompt"], "user")
    else:
        raise ValueError("row has no prompt")
    return prompt, c_reply, r_reply


def render_pair(
    prompt_messages: Sequence[Mapping], chosen_reply: str, rejected_reply: str, tokenizer
) -> tuple[list[int], list[int], list[int]]:
    """``(prompt_tokens, chosen_tokens, rejected_tokens)`` in the qwen3 chat layout.

    Both replies go through KTO's :func:`~.data.render_prompt_completion` after
    the same prompt messages, so both sides start with the same prompt tokens.
    """
    prompt = [dict(m) for m in prompt_messages]
    prompt_tokens, chosen_tokens = render_prompt_completion(
        prompt, [{"role": "assistant", "content": chosen_reply}], tokenizer)
    _, rejected_tokens = render_prompt_completion(
        prompt, [{"role": "assistant", "content": rejected_reply}], tokenizer)
    return prompt_tokens, chosen_tokens, rejected_tokens


def _pick_hf_split(ds, split, *, train_split, eval_split, eval_size, eval_ratio):
    """The rows of ``split`` ("train" or "eval") from a HuggingFace ``DatasetDict``."""
    names = list(ds.keys())
    if train_split is None and "train" not in ds:
        # Taking the first split instead can train on a test split (a local copy of
        # UltraFeedback lists test_prefs first).
        raise ValueError(f"the dataset has no 'train' split; pass --train_split (available: {names})")
    pool = train_split or "train"
    if pool not in ds:
        raise ValueError(f"split {pool!r} not in dataset; available: {names}")
    if eval_split and eval_split not in ds:
        raise ValueError(f"split {eval_split!r} not in dataset; available: {names}")
    held_out = eval_split or next(
        (n for n in ("test", "validation", "eval") if n in ds and n != pool), None
    )
    logger.info("Train split %r; eval split %s", pool,
                repr(held_out) if held_out is not None else f"carved from {pool!r}")
    if held_out is not None:
        if split == "eval":
            rows = ds[held_out].shuffle(seed=0)
            if eval_size is not None and eval_size < len(rows):
                rows = rows.select(range(eval_size))
            return rows
        return ds[pool].shuffle(seed=0)
    # No held-out split: eval is the head of one shuffle, train the tail.
    full = ds[pool].shuffle(seed=0)
    n_eval = min(eval_size, len(full)) if eval_size is not None else max(1, int(len(full) * eval_ratio))
    return full.select(range(n_eval)) if split == "eval" else full.select(range(n_eval, len(full)))


def load_pair_rows(
    dataset_path: str,
    split: str = "train",
    *,
    train_split: str | None = None,
    eval_split: str | None = None,
    eval_size: int | None = None,
    eval_ratio: float = 0.1,
    max_rows: int | None = None,
    revision: str | None = None,
) -> list[Mapping]:
    """Load the raw rows of ``split`` ("train", "eval" or "all").

    A local ``.jsonl`` is shuffled (seed 0) and carved by ``eval_size`` or
    ``eval_ratio``. A HuggingFace dataset uses ``train_split`` /
    ``eval_split`` (defaulting to :data:`KNOWN_SPLITS`, then to a ``test``,
    ``validation`` or ``eval`` split, then to carving the train split).
    ``revision`` pins a HuggingFace hub dataset to a commit, so its rows (and
    the reference cache keyed on their tokens) don't change under a hub update.
    A local path (a ``.jsonl`` file or a dataset folder) has no revision, so it
    is ignored there, with a warning.
    """
    local = os.path.exists(dataset_path)
    if revision and local:
        logger.warning("--dataset_revision %s is ignored for the local path %s", revision, dataset_path)
        revision = None
    if dataset_path.endswith(".jsonl"):
        rows = list(read_jsonl(dataset_path))
        if split in ("train", "eval"):
            random.Random(0).shuffle(rows)
            n_eval = min(eval_size, len(rows)) if eval_size is not None else max(1, int(len(rows) * eval_ratio))
            rows = rows[:n_eval] if split == "eval" else rows[n_eval:]
    else:
        import datasets

        known = KNOWN_SPLITS.get(dataset_path, (None, None))
        ds = datasets.load_dataset(dataset_path, revision=revision)
        if isinstance(ds, datasets.DatasetDict):
            rows = _pick_hf_split(
                ds, split, train_split=train_split or known[0],
                eval_split=eval_split or known[1], eval_size=eval_size, eval_ratio=eval_ratio,
            )
        else:
            rows = ds
        rows = list(rows)
    if max_rows is not None and split != "eval" and len(rows) > max_rows:
        rows = rows[:max_rows]
    logger.info("Loaded %d preference rows from %s (split=%s%s)", len(rows), dataset_path, split,
                f", revision={revision}" if revision else "")
    return rows


# === Pairs and batches ===============================================


@dataclass
class DpoPair:
    """One rendered preference pair: a shared prompt and two replies, as token ids."""

    prompt_tokens: list[int]
    chosen_tokens: list[int]
    rejected_tokens: list[int]

    def sides(self) -> tuple[Side, Side]:
        """The ``(chosen, rejected)`` sides in the shifted layout."""
        return (side_slice(self.prompt_tokens, self.chosen_tokens),
                side_slice(self.prompt_tokens, self.rejected_tokens))


def build_dpo_pairs(
    rows: Sequence[Mapping],
    tokenizer,
    *,
    max_length: int,
    row_token_limit: int | None = None,
) -> tuple[list[DpoPair], Counter]:
    """Render rows into :class:`DpoPair` objects; return them and the drop counts.

    A pair is dropped when its row has no usable pair (``bad_row``), has an
    empty reply (``empty_reply``), has the same chosen and rejected reply
    (``identical_replies``: its margin is 0 under any policy, so it adds no
    gradient but would count in ``dpo/num_pairs`` and ``dpo/accuracy``), fails
    to render (``render_error``), when a
    side (prompt + reply) exceeds ``max_length`` tokens (``side_too_long``), or
    when the service would refuse it (:func:`~.dpo.pair_drop_reason`).
    """
    dropped: Counter = Counter()
    rendered: list[DpoPair] = []
    for row in rows:
        try:
            prompt, chosen, rejected = row_to_pair(row)
        except ValueError:
            dropped["bad_row"] += 1
            continue
        if not chosen.strip() or not rejected.strip():
            dropped["empty_reply"] += 1
            continue
        if chosen == rejected:
            dropped["identical_replies"] += 1
            continue
        try:
            pt, ct, rt = render_pair(prompt, chosen, rejected, tokenizer)
        except Exception:
            dropped["render_error"] += 1
            continue
        if not pt or not ct or not rt:
            dropped["render_error"] += 1
            continue
        if len(pt) + max(len(ct), len(rt)) > max_length:
            dropped["side_too_long"] += 1
            continue
        rendered.append(DpoPair(pt, ct, rt))
    kept, refused = filter_pairs(rendered, row_token_limit, sides=DpoPair.sides)
    dropped.update(refused)
    return kept, dropped


def build_dpo_batches(
    dataset_path: str,
    tokenizer,
    *,
    batch_size: int,
    max_length: int,
    split: str = "train",
    train_split: str | None = None,
    eval_split: str | None = None,
    eval_size: int | None = None,
    eval_ratio: float = 0.1,
    max_rows: int | None = None,
    row_token_limit: int | None = None,
    revision: str | None = None,
) -> tuple[list[list[DpoPair]], Counter]:
    """Load, render, filter and batch a preference dataset.

    Returns ``(batches, dropped)``, with ``dropped`` counting the rows left out
    by reason.
    """
    rows = load_pair_rows(
        dataset_path, split, train_split=train_split, eval_split=eval_split,
        eval_size=eval_size, eval_ratio=eval_ratio, max_rows=max_rows, revision=revision,
    )
    pairs, dropped = build_dpo_pairs(
        rows, tokenizer, max_length=max_length, row_token_limit=row_token_limit)
    if dropped:
        logger.info("Dropped %d of %d %s rows: %s", sum(dropped.values()), len(rows), split,
                    dict(sorted(dropped.items())))
    batches = [pairs[i : i + batch_size] for i in range(0, len(pairs), batch_size)]
    logger.info("Built %d DPO pairs into %d %s batches", len(pairs), len(batches), split)
    return batches, dropped
