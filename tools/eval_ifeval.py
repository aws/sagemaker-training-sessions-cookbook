#!/usr/bin/env python3
"""Evaluate a model on IFEval (google/IFEval, 541 prompts).

Samples one response per prompt from the base model or a saved adapter on
SageMaker Training Sessions and reports the four standard IFEval accuracies
(prompt-level and instruction-level, strict and loose) plus per-category and
per-instruction breakdowns.

Sample a checkpoint (opens one sampling-only session, deleted at the end)::

    # The base model (ARN-less sampling client)
    python tools/eval_ifeval.py --model base \\
        --base_model Qwen/Qwen3.6-27B --base_model_arn "$BASE_MODEL_ARN" \\
        --role_arn "$ROLE_ARN" --model_package_group_arn "$MODEL_PACKAGE_GROUP_ARN" \\
        --output_s3_path "$OUTPUT_S3_PATH" --output_dir results/ifeval/base

    # A saved adapter: a model package ARN (sampler weights), or a run folder
    # whose checkpoints.jsonl names one (its final record's sampler_path)
    python tools/eval_ifeval.py --model <run_folder or model-package ARN> ...

Score responses that were already sampled, with no service call::

    # A JSONL of {"prompt", "response"} (the IFEval reference format) or a
    # training run's validation_examples.jsonl (one block per --step)
    python tools/eval_ifeval.py --score_responses results/<run>/validation_examples.jsonl --step 0

Writes ``ifeval_responses.jsonl`` (per-prompt verdicts and violation
messages) and ``ifeval_metrics.json`` to ``--output_dir``. Decoding defaults
to greedy (``--temperature 0``), the standard IFEval setting. Needs
``pip install -e '.[ifeval]'`` (datasets, langdetect, nltk); for sentence
counts identical to the reference, also ``python -m nltk.downloader punkt_tab``.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training_sessions_cookbook.rl.envs.ifeval import (  # noqa: E402
    check,
    ifeval_report,
    load_ifeval_rows,
    response_text,
)

logger = logging.getLogger("eval_ifeval")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IFEval evaluation (prompt/instruction-level, strict/loose).")
    src = p.add_argument_group("what to evaluate")
    src.add_argument("--model", default=None,
                     help="'base' (the ARN-less base model), a model package ARN "
                          "(sampler weights of an adapter), or a run folder whose "
                          "checkpoints.jsonl names one.")
    src.add_argument("--score_responses", default=None,
                     help="Score an existing JSONL of prompt/response records instead "
                          "of sampling (no service call).")
    src.add_argument("--step", type=int, default=None,
                     help="--score_responses on a validation_examples.jsonl: the "
                          "validation step to score (default: the last one).")
    src.add_argument("--ifeval_jsonl", default=None,
                     help="IFEval prompts as a local JSONL (the reference "
                          "input_data.jsonl); default: download google/IFEval.")
    src.add_argument("--max_prompts", type=int, default=None)
    svc = p.add_argument_group("service (sampling mode)")
    svc.add_argument("--base_model", default=None,
                     help="HF id of the base model, for --template auto.")
    svc.add_argument("--base_model_arn", default=None)
    svc.add_argument("--role_arn", default=None)
    svc.add_argument("--model_package_group_arn", default=None)
    svc.add_argument("--output_s3_path", default=None)
    svc.add_argument("--region", default="us-west-2")
    svc.add_argument("--lora_rank", type=int, default=64,
                     help="LoRA rank the sampling session opens with (it is never trained).")
    svc.add_argument("--template", default="hf",
                     choices=["auto", "hf", "gemma", "gpt_oss", "qwen3_general", "no"],
                     help="Prompt template; use the one the model was trained with.")
    svc.add_argument("--reasoning", default="off",
                     choices=["off", "low", "medium", "high", "auto"],
                     help="Reasoning level for templates that support it (see rl.train --reasoning).")
    svc.add_argument("--max_tokens", type=int, default=2048)
    svc.add_argument("--temperature", type=float, default=0.0,
                     help="Sampling temperature; 0 = greedy (IFEval's standard).")
    svc.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--output_dir", default=None,
                   help="Where to write ifeval_responses.jsonl / ifeval_metrics.json.")
    return p


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve_model_arn(model: str) -> Optional[str]:
    """``None`` for ``base``; a run folder resolves to its last checkpoint's ``sampler_path``."""
    if model == "base":
        return None
    if os.path.isdir(model):
        from training_sessions_cookbook.service.checkpoint_utils import get_last_checkpoint

        record = get_last_checkpoint(model, required_key="sampler_path")
        if record is None:
            raise SystemExit(f"{model}/checkpoints.jsonl has no record with a sampler_path")
        return record.sampler_path
    return model


def responses_from_file(path: str, rows: list[dict], step: Optional[int] = None) -> list[str]:
    """Align a JSONL of ``{"prompt", "response"}`` records with ``rows`` by prompt text.

    A ``validation_examples.jsonl`` (records carry ``step``) is filtered to
    ``step`` (default: the last step present); with several samples per
    prompt the first (``sample`` 0 / unset) is used. A prompt with no record
    scores as an empty response.
    """
    records = _read_jsonl(path)
    if records and "step" in records[0]:
        steps = sorted({r["step"] for r in records})
        chosen = steps[-1] if step is None else step
        if chosen not in steps:
            raise SystemExit(f"step {chosen} not in {path} (steps: {steps})")
        records = [r for r in records if r["step"] == chosen and not r.get("sample")]
    by_prompt = {}
    for r in records:
        by_prompt.setdefault(r["prompt"], r["response"])
    missing = sum(1 for row in rows if row["question"] not in by_prompt)
    if missing:
        logger.warning("%d of %d IFEval prompts have no response in %s (scored as empty)",
                       missing, len(rows), path)
    return [by_prompt.get(row["question"], "") for row in rows]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def make_template_fn(template: str, base_model: Optional[str], tokenizer, reasoning: str):
    """``observation -> token ids``, mirroring ``rl.train``'s ``--template`` resolution."""
    from training_sessions_cookbook.rl import prompts

    if template == "auto":
        fn = lambda obs: prompts.apply_auto(obs, base_model or "", tokenizer, reasoning=reasoning)  # noqa: E731
    elif template == "hf":
        fn = lambda obs: prompts.apply_hf(obs, tokenizer, reasoning=reasoning)  # noqa: E731
    elif template == "gemma":
        fn = lambda obs: prompts.apply_gemma(obs, tokenizer, reasoning=reasoning)  # noqa: E731
    elif template == "gpt_oss":
        fn = lambda obs: prompts.apply_gpt_oss(obs, reasoning=reasoning)  # noqa: E731
    else:
        fn = prompts.TEMPLATE_FACTORY[template]
    return lambda obs: prompts.encode_prompt(fn(obs), tokenizer)


async def _sample_one(client, tokens, sampling_params):
    out = client.sample_async(prompt=tokens, num_samples=1, sampling_params=sampling_params)
    if inspect.isawaitable(out):
        out = await out
    if hasattr(out, "result_async"):
        out = await out.result_async()
    return list(out.sequences[0].tokens)


async def sample_responses(client, rows, *, tokenizer, template_fn, sampling_params,
                           concurrency: int = 64) -> list[str]:
    """One decoded completion per row (special tokens kept; scoring strips reasoning)."""
    sem = asyncio.Semaphore(max(1, concurrency))
    done = 0

    async def one(row):
        nonlocal done
        async with sem:
            try:
                tokens = await _sample_one(client, template_fn(row["question"]), sampling_params)
                text = tokenizer.decode(tokens)
            except Exception as exc:  # a failed sample scores as an empty response
                logger.warning("sample failed for prompt %r: %r", row["question"][:60], exc)
                text = ""
        done += 1
        if done % 50 == 0 or done == len(rows):
            logger.info("sampled %d / %d", done, len(rows))
        return text

    return list(await asyncio.gather(*[one(r) for r in rows]))


def sample_with_service(args, rows) -> list[str]:
    """Open a sampling-only session, sample every prompt, delete the session."""
    from sagemaker.train.training_session import SamplingParams

    from training_sessions_cookbook.service import bind_sampling_weights, open_session

    missing = [k for k in ("base_model_arn", "role_arn", "model_package_group_arn", "output_s3_path")
               if not getattr(args, k)]
    if missing:
        raise SystemExit("sampling needs: " + ", ".join(f"--{m}" for m in missing))
    arn = resolve_model_arn(args.model)
    session_name = f"ifeval-eval-{int(time.time())}"
    svc, tc, tokenizer = open_session(
        session_name=session_name, base_model_arn=args.base_model_arn,
        model_package_group_arn=args.model_package_group_arn, role_arn=args.role_arn,
        output_s3_path=args.output_s3_path, lora_rank=args.lora_rank,
        lora_alpha=args.lora_rank, region=args.region,
        user_metadata={"role": "ifeval-eval"},
    )
    try:
        if arn:
            # Bind the adapter, then sample it (the distill checkpoint-teacher pattern).
            logger.info("Loading adapter for sampling: %s", arn)
            bind_sampling_weights(tc, arn)
            client = tc.create_sampling_client(model_package_arn=arn)
        else:
            client = tc.create_sampling_client()  # ARN-less = the base model
        params = SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature)
        template_fn = make_template_fn(args.template, args.base_model, tokenizer, args.reasoning)
        return asyncio.run(sample_responses(
            client, rows, tokenizer=tokenizer, template_fn=template_fn,
            sampling_params=params, concurrency=args.concurrency))
    finally:
        try:
            svc.delete_session(session_name, stop_if_active=True)
            logger.info("Deleted session %s", session_name)
        except Exception as exc:
            logger.warning("Could not delete session %s: %r", session_name, exc)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def write_outputs(output_dir: str, rows, responses, report: dict, meta: dict) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "ifeval_responses.jsonl"), "w") as f:
        for row, response in zip(rows, responses):
            results = check(row, response_text(response))
            f.write(json.dumps({
                "key": row.get("id"), "prompt": row["question"], "response": response,
                "follow_all_instructions": all(ok for _, ok, _ in results),
                "instructions": [{"instruction_id": i, "ok": ok, "message": m}
                                 for i, ok, m in results],
            }) + "\n")
    with open(os.path.join(output_dir, "ifeval_metrics.json"), "w") as f:
        json.dump({**meta, **report}, f, indent=2)


def format_summary(report: dict, label: str) -> str:
    lines = [f"IFEval ({label}, {report['num_prompts']} prompts, tokenizer: "
             f"{report['tokenizer_backend']})",
             f"  prompt-level strict      {report['prompt_strict']:.4f}",
             f"  instruction-level strict {report['inst_strict']:.4f}",
             f"  prompt-level loose       {report['prompt_loose']:.4f}",
             f"  instruction-level loose  {report['inst_loose']:.4f}",
             "  by category (strict / loose):"]
    for name, acc in report["by_category"].items():
        lines.append(f"    {name:22s} {acc['strict']:.3f} / {acc['loose']:.3f}  (n={acc['count']})")
    return "\n".join(lines)


def main(argv=None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if bool(args.model) == bool(args.score_responses):
        raise SystemExit("pass exactly one of --model or --score_responses")
    rows = load_ifeval_rows(_read_jsonl(args.ifeval_jsonl) if args.ifeval_jsonl else None)
    if args.max_prompts is not None:
        rows = rows[: args.max_prompts]
    if args.score_responses:
        responses = responses_from_file(args.score_responses, rows, args.step)
        label = args.score_responses
    else:
        responses = sample_with_service(args, rows)
        label = args.model
    report = ifeval_report(rows, responses)
    print(format_summary(report, label))
    if args.output_dir:
        meta = {"model": args.model, "score_responses": args.score_responses,
                "temperature": args.temperature, "max_tokens": args.max_tokens,
                "template": args.template}
        write_outputs(args.output_dir, rows, responses, report, meta)
        print(f"Wrote {args.output_dir}/ifeval_metrics.json and ifeval_responses.jsonl")
    return report


if __name__ == "__main__":
    main()
