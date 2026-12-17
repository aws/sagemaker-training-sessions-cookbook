#!/usr/bin/env python3
"""Grade code responses against held-out OpenCodeInstruct unit tests, in SandboxFusion.

Answers: how much of the coding ability the domain SFT installed survives the OPD or GRPO instruction-following recovery? Pair with
``tools/prepare_code_eval.py``, which builds a set disjoint from the SFT data.

**Faithful to how the dataset was built.** OpenCodeInstruct's own pipeline
generated unit tests per problem, executed each candidate solution against them,
and recorded ``tests_execution_status`` / ``average_test_score``. This does the
same thing to the student's solution: run it against those same asserts and
require all of them to pass. The tests are used as shipped -- no rewriting, no
subsetting, no reinterpretation.

**Execution goes through the project's own grader substrate**, the SandboxFusion
container that ``rl/envs/sandbox.py`` drives for Code RL training and
validation, via the same ``SandboxFusionClient`` and the same ``SANDBOX_URL`` /
``SANDBOX_MAX_CONCURRENCY`` settings. It calls ``client.run()`` rather than
``sandbox_check_correctness()`` because the latter wraps the **LiveCodeBench**
harness, which drives stdin/stdout ``input_output`` pairs; OpenCodeInstruct
ships self-contained ``assert`` statements, so there is no LCB sample to build.
``client.run()`` is the generic entry point that wrapper itself is built on, and
a SandboxFusion ``status == "Success"`` requires exit code 0 -- which for a
solution followed by its asserts is exactly "every test passed".

Code is extracted with the repo's own ``extract_code_from_model``; if that
import fails this tool refuses to run rather than silently substituting a
different extractor and producing numbers that are not comparable.

Bring the sandbox up first, then self-test, then grade::

    bash tools/sandbox_up.sh                      # -> export SANDBOX_URL=...
    export SANDBOX_URL=http://localhost:8080/run_code

    # 1. Sanity: the dataset's OWN solutions must score ~1.0 here. Anything
    #    lower is the sandbox or the wiring, not the model.
    python tools/eval_code_retention.py --eval_set data/opencodeinstruct_eval.jsonl --reference

    # 2. A model's sampled responses
    python tools/eval_code_retention.py \\
        --eval_set data/opencodeinstruct_eval.jsonl \\
        --responses results/<run>/code_responses.jsonl \\
        --output_dir results/<run>/code_retention

``frac_no_code`` is reported separately from wrong answers: "emitted prose
instead of code" is a different regression from "wrote broken code", and is
exactly the failure instruction-following recovery might introduce.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import defaultdict


def _repo_imports():
    """The project's extractor and sandbox client. Hard-fails rather than substituting."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    try:
        from training_sessions_cookbook.rl.envs.lcb_utils import extract_code_from_model
        from training_sessions_cookbook.rl.envs.sandbox import _get_client
    except Exception as exc:                      # noqa: BLE001
        raise SystemExit(
            f"cannot import the project's grader ({exc!r}).\n"
            f"This tool deliberately does NOT fall back to a private extractor or a "
            f"local subprocess: a different grading substrate produces numbers that "
            f"are not comparable to this project's other code results.\n"
            f"Install deps with `pip install -e .` and retry."
        )
    return extract_code_from_model, _get_client


def load_eval_set(path: str) -> list[dict]:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    bad = [r.get("id") for r in rows if not r.get("test_code")]
    if bad:
        raise SystemExit(f"{len(bad)} eval rows have no test_code; rebuild with "
                         f"tools/prepare_code_eval.py")
    return rows


def load_responses(path: str, step: int | None) -> dict[str, list[str]]:
    """``{prompt: [response, ...]}`` from a flat JSONL or validation_examples.jsonl."""
    by_prompt: dict[str, list[str]] = defaultdict(list)
    for line in open(path):
        if not line.strip():
            continue
        rec = json.loads(line)
        if step is not None and rec.get("step") not in (None, step):
            continue
        prompt = (rec.get("prompt") or rec.get("question") or "").strip()
        resp = rec.get("response") or rec.get("completion") or rec.get("text") or ""
        if prompt:
            by_prompt[prompt].append(resp)
    return by_prompt


def _detail(ok: bool, data: dict, timeout: float) -> str:
    """A short, groupable reason.

    Reads return_code / stdout / execution_time, not just stderr: a CLI-style
    solution exits 1 with its usage text on STDOUT and an empty stderr, and a
    solution that starts a web server produces no error at all - it just runs
    until the timeout. Both reported as a bare "Failed" before this, which is
    useless for telling a model regression from an ungradeable problem.
    """
    if ok:
        return "pass"
    if "error" in data:
        return f"sandbox_error:{str(data['error'])[:120]}"
    run = data.get("run_result") or {}
    stderr = (run.get("stderr") or "").strip()
    stdout = (run.get("stdout") or "").strip()
    rc = run.get("return_code")
    elapsed = run.get("execution_time") or 0.0
    # A server/daemon never returns; it is killed at the deadline.
    if elapsed >= timeout * 0.95:
        hint = "server" if ("Running on http" in stderr or "Serving" in stdout) else ""
        return f"timeout{':' + hint if hint else ''}"
    if "AssertionError" in stderr:
        return "assert"
    if "Usage:" in stdout or "usage:" in stdout:
        return "needs_argv"
    if "FileNotFoundError" in stderr or "does not exist" in stdout:
        return "needs_file"
    tail = (stderr or stdout).splitlines()
    if tail:
        return f"exit_{rc}:{tail[-1][:120]}"
    return f"exit_{rc}:{data.get('status', 'unknown')}"


async def grade_all(rows_and_text, extract, get_client, timeout: float):
    client = get_client()          # pooled; honours SANDBOX_MAX_CONCURRENCY

    async def one(row, text):
        code = extract(text) or ""
        if not code:
            return {"id": row.get("id"), "prompt": row["prompt"], "passed": False,
                    "detail": "no_code", "had_code": False, "response": text}
        ok, data = await client.run(
            code=code + "\n" + row["test_code"] + "\n",
            files={}, timeout=timeout, language="python",
        )
        return {"id": row.get("id"), "prompt": row["prompt"], "passed": bool(ok),
                "detail": _detail(bool(ok), data, timeout), "had_code": True,
                "response": text}

    results = await asyncio.gather(*(one(r, t) for r, t in rows_and_text))
    await client.close()
    return list(results)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--eval_set", required=True, help="Output of tools/prepare_code_eval.py.")
    p.add_argument("--responses", default=None,
                   help="JSONL of {prompt, response}, or a validation_examples.jsonl.")
    p.add_argument("--step", type=int, default=None,
                   help="With a validation_examples.jsonl: which step's block to score.")
    p.add_argument("--reference", action="store_true",
                   help="Sanity pass: grade the dataset's own solutions (expect ~1.0).")
    p.add_argument("--timeout", type=float, default=10.0,
                   help="Per-submission sandbox run_timeout, seconds.")
    p.add_argument("--max_prompts", type=int, default=None)
    p.add_argument("--output_dir", default=None)
    args = p.parse_args(argv)

    if not args.reference and not args.responses:
        raise SystemExit("pass --responses <jsonl>, or --reference for the sanity pass")

    extract, get_client = _repo_imports()
    rows = load_eval_set(args.eval_set)
    if args.max_prompts:
        rows = rows[: args.max_prompts]

    missing_prompts = 0
    if args.reference:
        jobs = [(r, r.get("reference_solution", "")) for r in rows]
    else:
        by_prompt = load_responses(args.responses, args.step)
        jobs = []
        for r in rows:
            got = by_prompt.get(r["prompt"].strip())
            if not got:
                missing_prompts += 1
                continue
            jobs.extend((r, resp) for resp in got)
    if not jobs:
        raise SystemExit("no (prompt, response) pairs matched the eval set - check "
                         "--responses/--step, and that prompts are byte-identical")

    print(f"grading {len(jobs)} submissions over {len(rows)} prompts via "
          f"{os.getenv('SANDBOX_URL', 'http://localhost:8080/run_code')}", file=sys.stderr)
    results = asyncio.run(grade_all(jobs, extract, get_client, args.timeout))

    per_prompt: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        per_prompt[r["prompt"]].append(r["passed"])
    avg_at_k = sum(sum(v) / len(v) for v in per_prompt.values()) / len(per_prompt)
    pass_at_k = sum(any(v) for v in per_prompt.values()) / len(per_prompt)
    sandbox_errors = sum(1 for r in results if r["detail"].startswith("sandbox_error"))
    reasons: dict[str, int] = defaultdict(int)
    for r in results:
        if not r["passed"]:
            reasons[r["detail"].split(":")[0]] += 1

    metrics = {
        "mode": "reference_sanity" if args.reference else "model",
        "eval_set": args.eval_set,
        "prompts": len(per_prompt), "submissions": len(results),
        "avg_at_k": round(avg_at_k, 4), "pass_at_k": round(pass_at_k, 4),
        "frac_no_code": round(sum(1 for r in results if not r["had_code"]) / len(results), 4),
        "sandbox_errors": sandbox_errors,
        "prompts_without_responses": missing_prompts,
        "failure_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
    }
    print(json.dumps(metrics, indent=2))

    if sandbox_errors:
        print(f"\n{sandbox_errors} SANDBOX ERRORS - these are infrastructure failures, "
              f"not model failures, and they are counted as 0 above. Fix the sandbox "
              f"(bash tools/sandbox_up.sh --logs) and re-run before interpreting.",
              file=sys.stderr)
    if args.reference and avg_at_k < 0.95:
        print(f"\nREFERENCE SANITY LOW: the dataset's own solutions score {avg_at_k:.4f} "
              f"here, expected ~1.0. Investigate before trusting any model number - the "
              f"gap is in the harness or the sandbox image, not in the data. "
              f"Reasons: {metrics['failure_reasons']}", file=sys.stderr)

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "code_retention_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        with open(os.path.join(args.output_dir, "code_retention_results.jsonl"), "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print(f"\nwrote {args.output_dir}/code_retention_{{metrics.json,results.jsonl}}")


if __name__ == "__main__":
    main()
