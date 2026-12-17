"""Turning sandbox results into solver-visible feedback text.

Two levels of disclosure, matching what a developer gets when testing against
a problem's examples while the judge's tests stay hidden:

* :func:`sandbox_details_text` - the full sandbox output of a run (the
  LiveCodeBench harness prints the first failing test's metadata: error type,
  input, expected and actual output; compile and runtime errors land in
  stderr). Only safe to show for tests the solver is allowed to see.
* :func:`hidden_test_failure_summary` - the failure *type* only (Wrong Answer,
  Time Limit Exceeded, ...), with no input or output, for a hidden test.

Stdlib only.
"""

from __future__ import annotations

import re
from typing import Any, Optional

_ERROR_MESSAGE_RE = re.compile(r"""['"]error_message['"]\s*:\s*['"]([^'"]+)['"]""")


def sandbox_details_text(details: Any) -> Optional[str]:
    """The stdout/stderr of a sandbox run (compile then run), or the sandbox error.

    Returns ``None`` when the run produced no text.
    """
    if not isinstance(details, dict) or not details:
        return None
    parts: list[str] = []
    for key in ("compile_result", "run_result"):
        result = details.get(key)
        if not isinstance(result, dict):
            continue
        for stream in ("stdout", "stderr"):
            text = (result.get(stream) or "").strip()
            if text:
                parts.append(text)
    if not parts and details.get("error"):
        parts.append(str(details["error"]))
    return "\n".join(parts) if parts else None


def hidden_test_failure_summary(details: Any) -> str:
    """One line naming how a hidden test failed, without revealing the test."""
    kind = None
    text = sandbox_details_text(details) or ""
    match = _ERROR_MESSAGE_RE.search(text)
    if match:
        kind = match.group(1)
    elif isinstance(details, dict) and isinstance(details.get("run_result"), dict):
        status = details["run_result"].get("status")
        if status and status != "Finished":
            kind = str(status)
    suffix = f": {kind}" if kind else ""
    return ("Your solution passed the example tests from the problem statement "
            f"but failed a hidden test{suffix}.")
