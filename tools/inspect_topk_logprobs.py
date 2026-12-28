#!/usr/bin/env python3
"""Inspect top-K log-probs: score a text and print the model's top-K at every position.

``compute_logprobs`` returns one log-prob per position, for the token that is
there. One ``sample`` request with ``include_prompt_logprobs=True,
topk_prompt_logprobs=K`` also returns the K most likely tokens at every
position (see :mod:`training_sessions_cookbook.distill.topk`). This script:

1. tokenizes a short chat (``--text``, ``--messages`` or a built-in example) and
   sends it as the prompt;
2. prints each position: the actual token, its log-prob, its rank inside the
   top-K, and the top few alternatives;
3. checks what top-K-based methods rely on: the actual token's log-prob equals
   its own top-K entry, how often the actual token is inside the top-K, and how
   much probability mass the K entries cover;
4. with ``--compare_compute_logprobs``, checks ``prompt_logprobs`` against
   ``compute_logprobs`` (what distillation recipes score with today).

The sampling client opens an implicit training session, stopped when the script
exits::

    python tools/inspect_topk_logprobs.py --region us-west-2 --role_arn "$ROLE_ARN" \\
        --base_model <id from list_base_models()> --k 5 --compare_compute_logprobs

    # a saved checkpoint instead of the base model
    python tools/inspect_topk_logprobs.py --region us-west-2 --role_arn "$ROLE_ARN" \\
        --model_package_arn <arn> --tokenizer <HF tokenizer id> --k 5

    # re-run a saved run (flags on the command line override the file)
    python tools/inspect_topk_logprobs.py --config results/inspect_topk_logprobs/config.json --k 20

``--output`` also writes the run's flags as ``config.json`` next to it, in the
shape ``--config`` reads, without account values (``--role_arn``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics

from training_sessions_cookbook.distill.topk import (
    SERVICE_MIN_MAX_TOKENS,
    check_k,
    prompt_topk_async,
    topk_mass,
)
from training_sessions_cookbook.service.config_file import apply_config_defaults, parse_known_config_path

EXAMPLE = [
    {"role": "user", "content": "What is the capital of France? Answer in one word."},
    {"role": "assistant", "content": "Paris"},
]


def build_tokens(tokenizer, args) -> list[int]:
    """Render the chat with the model's own template, exactly as it would be trained or sampled."""
    messages = json.loads(args.messages) if args.messages else EXAMPLE
    if args.text:
        messages = [{"role": "user", "content": args.text}]
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def report(tokenizer, tokens, res, n_alt: int) -> dict:
    """Print one line per position and return the summary checks."""
    dec = lambda t: repr(tokenizer.decode([t]))
    print(f"{'pos':>4}  {'token':<18} {'logprob':>8}  {'rank':>4}  top-{min(n_alt, res.k)} (token: logprob)")
    ranks, mass, parity = [], [], []
    for i in range(1, len(tokens)):
        row, lp = res.topk[i], res.logprobs[i]
        if not row or lp is None:
            continue
        ids = [t for t, _ in row]
        rank = ids.index(tokens[i]) + 1 if tokens[i] in ids else None
        if rank:
            parity.append(abs(row[rank - 1][1] - lp))
        ranks.append(rank)
        mass.append(topk_mass(row))
        alts = ", ".join(f"{dec(t)}: {x:.2f}" for t, x in row[:n_alt])
        print(f"{i:>4}  {dec(tokens[i]):<18} {lp:>8.3f}  {rank or f'>{res.k}':>4}  {alts}")
    inside = [r for r in ranks if r]
    summary = {
        "positions": len(ranks),
        "actual_token_in_topk": len(inside) / max(1, len(ranks)),
        "actual_token_is_top1": sum(r == 1 for r in inside) / max(1, len(ranks)),
        "mean_topk_mass": statistics.fmean(mass) if mass else 0.0,
        "min_topk_mass": min(mass) if mass else 0.0,
        "max_abs_diff_logprob_vs_topk_entry": max(parity) if parity else 0.0,
    }
    print("\n" + json.dumps(summary, indent=2))
    return summary


async def fetch_topk_and_logprobs(args, tokens):
    """Return ``(topk, compute_logprobs)`` for ``tokens`` from one sampling session.

    ``topk`` is the aligned :class:`PromptTopK` from one ``sample`` call;
    ``compute_logprobs`` is that call's raw output (N values, ``None`` first), or
    ``None`` unless ``--compare_compute_logprobs`` is set. Both share the session,
    which the ``with`` block stops on return.
    """
    from sagemaker.train.training_session import SamplingParams, ServiceClient

    svc = ServiceClient(region=args.region, role_arn=args.role_arn)
    target = ({"model_package_arn": args.model_package_arn} if args.model_package_arn
              else {"base_model": args.base_model})
    with svc.create_sampling_client(**target) as sc:
        params = SamplingParams(max_tokens=args.max_tokens, temperature=1.0)
        res = await prompt_topk_async(sc, tokens, len(tokens), args.k, params)
        cl = await sc.compute_logprobs_async(tokens) if args.compare_compute_logprobs else None
    return res, cl


# Flags never written to a saved config: account values, and where this run's files went.
_NOT_SAVED = {"config", "role_arn", "output"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None,
                   help="JSON of flag values (e.g. a saved results/<run>/config.json); flags on the command line win")
    # One of the two is required; checked after parsing so a --config can supply it.
    src = p.add_mutually_exclusive_group()
    src.add_argument("--base_model", help="base model id (see ServiceClient().list_base_models())")
    src.add_argument("--model_package_arn", help="score a saved checkpoint instead of the base model")
    p.add_argument("--tokenizer", default=None, help="HF tokenizer id (default: --base_model)")
    p.add_argument("--region", default=os.environ.get("AWS_REGION", "us-west-2"))
    p.add_argument("--role_arn", default=os.environ.get("ROLE_ARN"),
                   help="IAM role the session runs as (default: $ROLE_ARN, see env.example.sh)")
    p.add_argument("--k", type=int, default=5, help="top-K per position (1-20)")
    p.add_argument("--max_tokens", type=int, default=SERVICE_MIN_MAX_TOKENS,
                   help="tokens to generate after the prompt; only the prompt is used, so keep this at "
                        "the service minimum")
    p.add_argument("--text", default=None, help="score a single user turn instead of the built-in chat")
    p.add_argument("--messages", default=None, help="JSON list of chat messages to score")
    p.add_argument("--show", type=int, default=3, help="alternatives printed per position")
    p.add_argument("--compare_compute_logprobs", action="store_true")
    p.add_argument("--output", default=None,
                   help="write the aligned rows and summary as JSON, and this run's flags as config.json beside it")
    return p


def parse_args(argv=None) -> argparse.Namespace:
    """Parse flags, seeding defaults from ``--config`` the same way the recipes do."""
    p = build_parser()
    config_path = parse_known_config_path(argv)
    if config_path is not None:
        apply_config_defaults(p, config_path)
    args = p.parse_args(argv)
    if bool(args.base_model) == bool(args.model_package_arn):
        p.error("give exactly one of --base_model or --model_package_arn (on the command line or in --config)")
    check_k(args.k)
    if not args.role_arn:
        p.error("--role_arn (or $ROLE_ARN) is required")
    if args.model_package_arn and not args.tokenizer:
        p.error("--tokenizer is required with --model_package_arn")
    return args


def saved_config(args: argparse.Namespace) -> dict:
    """This run's flags in the shape ``--config`` reads back (account values left out)."""
    return {k: v for k, v in vars(args).items() if k not in _NOT_SAVED}


def main(argv=None) -> None:
    args = parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.base_model)
    tokens = build_tokens(tokenizer, args)
    print(f"{len(tokens)} tokens, k={args.k}\n")

    res, cl = asyncio.run(fetch_topk_and_logprobs(args, tokens))
    summary = report(tokenizer, tokens, res, args.show)
    if cl is not None:
        cl = [None] + [None if x is None else float(x) for x in list(cl)[1:]]
        diffs = [abs(a - b) for a, b in zip(res.logprobs[1:], cl[1:]) if a is not None and b is not None]
        summary["max_abs_diff_prompt_logprobs_vs_compute_logprobs"] = max(diffs) if diffs else None
        print(f"prompt_logprobs vs compute_logprobs: max |diff| = "
              f"{summary['max_abs_diff_prompt_logprobs_vs_compute_logprobs']}")
    if summary["max_abs_diff_logprob_vs_topk_entry"] > 1e-3:
        print("WARNING: an actual token's log-prob differs from its own top-K entry")
    if args.output:
        with open(args.output, "w") as fh:
            json.dump({"tokens": tokens, "k": res.k, "logprobs": res.logprobs, "topk": res.topk,
                       "summary": summary}, fh)
        config_out = os.path.join(os.path.dirname(os.path.abspath(args.output)), "config.json")
        with open(config_out, "w") as fh:
            json.dump(saved_config(args), fh, indent=2)
        print(f"wrote {args.output} and {config_out} (re-run with --config {config_out})")


if __name__ == "__main__":
    main()
