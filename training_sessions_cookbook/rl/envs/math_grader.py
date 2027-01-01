"""Verifiable final-answer checking for competition math.

Stdlib only. The answer is the content of the last ``\\boxed{...}`` (or
``\\fbox{...}``) in the response's final segment, else the last ``Answer: ...``
line. The final segment is the text after the last
``</think>`` (or gpt-oss's ``<|channel|>final<|message|>``) when the response
has one, else the whole response: thinking-on responses are graded on their
answer, not on a ``\\boxed`` written mid-reasoning; a response truncated
inside its reasoning has no ``</think>`` and is graded as a whole.

Comparison (:func:`answers_match`):

1. both sides are normalised (``\\text{}`` / ``\\left`` / spacing / ``$`` /
   ``\\dfrac`` / degree and percent signs removed, a trailing period dropped)
   and compared as strings;
2. when the gold answer is a number (integer, decimal or fraction; AIME
   answers are integers), the prediction is parsed as one (also the
   right-hand side of ``m + n = 277``) and compared exactly with
   :class:`fractions.Fraction`. This decides integer-answer sets on its own,
   so their reward does not depend on whether ``math_verify`` is installed;
3. otherwise (LaTeX answers such as Skywork-OR1's ``\\frac{\\sqrt{3}}{2}``),
   ``grader="auto"`` asks `math_verify <https://github.com/huggingface/Math-Verify>`_
   when it is importable, and ``grader="math_verify"`` requires it.
   ``grader="builtin"`` never uses it. ``math_verify`` runs with its signal
   timeouts disabled, since grading can run outside the main thread.
"""

from __future__ import annotations

import os
import re
import threading
from fractions import Fraction
from typing import Optional

GRADERS = ("auto", "builtin", "math_verify")

_FINAL_MARKERS = ("<|channel|>final<|message|>", "</think>")
_BOX_COMMANDS = ("\\boxed", "\\fbox")
_ANSWER_LINE = re.compile(
    r"^[ \t>*_#]*(?:final[ \t]+)?answer[ \t*_]*[:：][ \t]*(.+?)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_TEXT_WRAPPERS = re.compile(
    r"\\(?:text|textbf|textrm|textit|mathrm|mathbf|mathit|mbox|operatorname)\s*\{([^{}]*)\}")
_SPACING = ("\\!", "\\,", "\\;", "\\:", "\\ ", "\\quad", "\\qquad", "~")
_INT = re.compile(r"[-+]?\d+")
_THOUSANDS = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_DECIMAL = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+)")
_LATEX_FRAC = re.compile(r"([-+]?)\\frac\{([-+]?\d+)\}\{([-+]?\d+)\}")
_SLASH_FRAC = re.compile(r"([-+]?\d+)/([-+]?\d+)")


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def final_segment(text: str) -> str:
    """The text after the last answer marker (``</think>``, harmony ``final``), else ``text``."""
    text = text or ""
    for marker in _FINAL_MARKERS:
        if marker in text:
            return text.rsplit(marker, 1)[-1]
    return text


def _box_content(text: str, start: int) -> Optional[str]:
    """Content of the box command whose name ends at ``start``; ``None`` when unbalanced."""
    i = start
    while i < len(text) and text[i] in " \t":
        i += 1
    if i >= len(text):
        return None
    if text[i] != "{":  # "\boxed 5"
        match = re.match(r"[^\s$]+", text[i:])
        return match.group(0) if match else None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None


def last_boxed(text: str) -> Optional[str]:
    """Content of the last balanced ``\\boxed{...}`` / ``\\fbox{...}`` in ``text``, or ``None``."""
    if not text:
        return None
    positions = []
    for command in _BOX_COMMANDS:
        positions += [(m.start(), m.end()) for m in re.finditer(re.escape(command), text)]
    for _, end in sorted(positions, reverse=True):
        content = _box_content(text, end)
        if content is not None:
            return content.strip()
    return None


def last_answer_line(text: str) -> Optional[str]:
    """The value of the last ``Answer: ...`` line, or ``None``."""
    matches = _ANSWER_LINE.findall(text or "")
    if not matches:
        return None
    value = matches[-1].strip().strip("*_").strip()
    boxed = last_boxed(value)
    return boxed if boxed is not None else (value or None)


def extract_answer(response: str) -> Optional[str]:
    """The final answer of a response: last ``\\boxed{}``, else last ``Answer:`` line."""
    segment = final_segment(response)
    boxed = last_boxed(segment)
    if boxed is not None:
        return boxed
    return last_answer_line(segment)


# ---------------------------------------------------------------------------
# Normalisation and comparison
# ---------------------------------------------------------------------------


def normalize_answer(answer: Optional[str]) -> str:
    """A canonical string form of a LaTeX / plain answer (see the module docstring)."""
    s = str(answer or "").strip()
    previous = None
    while previous != s:  # nested \text{\textbf{..}}
        previous = s
        s = _TEXT_WRAPPERS.sub(r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    for token in _SPACING:
        s = s.replace(token, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "")
    s = s.replace("\\%", "").replace("%", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    s = s.rstrip(".")
    if len(s) > 2 and s[0] == "{" and s[-1] == "}" and s.count("{") == 1:
        s = s[1:-1]
    return s


def to_number(s: str) -> Optional[Fraction]:
    """``s`` (normalised) as an exact number: integer, decimal, ``a/b`` or ``\\frac{a}{b}``."""
    if not s:
        return None
    if _THOUSANDS.fullmatch(s):
        s = s.replace(",", "")
    try:
        if _INT.fullmatch(s):
            return Fraction(int(s))
        if _DECIMAL.fullmatch(s):
            return Fraction(s)
        match = _LATEX_FRAC.fullmatch(s) or _SLASH_FRAC.fullmatch(s)
        if match:
            groups = match.groups()
            sign = -1 if len(groups) == 3 and groups[0] == "-" else 1
            num, den = int(groups[-2]), int(groups[-1])
            return None if den == 0 else sign * Fraction(num, den)
    except (ValueError, ZeroDivisionError):
        return None
    return None


def _number_of_prediction(s: str) -> Optional[Fraction]:
    """A prediction as a number, also accepting ``m+n=277`` (the right-hand side)."""
    value = to_number(s)
    if value is None and "=" in s:
        value = to_number(s.rsplit("=", 1)[-1])
    return value


def math_verify_available() -> bool:
    try:
        import math_verify  # noqa: F401
    except Exception:
        return False
    return True


def _verify_timeout() -> Optional[int]:
    """Seconds allowed per math_verify parse/verify, or ``None`` (no limit).

    math_verify enforces its timeouts with ``signal.alarm``, which only works on the main
    thread; elsewhere they must stay off. Without a limit a pathological prediction can hang
    the grader indefinitely: on 2026-12-15 sympy spent 2+ h in ``Sum.euler_maclaurin`` on one
    GRPO rollout answer and stalled the whole training run. ``MATH_VERIFY_TIMEOUT_SECONDS``
    overrides the default (0 disables).
    """
    if threading.current_thread() is not threading.main_thread():
        return None
    seconds = int(os.environ.get("MATH_VERIFY_TIMEOUT_SECONDS", "10"))
    return seconds if seconds > 0 else None


_POOL = None
_POOL_LOCK = threading.Lock()


def _reset_pool() -> None:
    """Drop the grading pool, killing its workers (one may be stuck in sympy)."""
    global _POOL
    with _POOL_LOCK:
        pool, _POOL = _POOL, None
    if pool is not None:
        for proc in list(getattr(pool, "_processes", {}).values()):
            try:
                proc.kill()
            except Exception:
                pass
        pool.shutdown(wait=False, cancel_futures=True)


def _math_verify_match_isolated(prediction: str, gold: str) -> bool:
    """``_math_verify_match`` in a worker process, for callers off the main thread.

    math_verify's timeouts use ``signal.alarm`` and only work on a main thread; graders that run
    in executor threads (eval.checkpoints) otherwise hang forever on a pathological prediction
    (seen 2026-12-16: an eval stalled in sympy ``simplify``). A pool worker runs the task on its
    own main thread, so the signal timeouts work there; a hard ``result`` timeout backs it up and
    recycles the pool if a worker still wedges.
    """
    import concurrent.futures
    global _POOL
    seconds = int(os.environ.get("MATH_VERIFY_TIMEOUT_SECONDS", "10")) or 10
    with _POOL_LOCK:
        if _POOL is None:
            import multiprocessing
            ctx = os.environ.get("MATH_VERIFY_MP_CONTEXT")  # e.g. "fork"; default: platform's
            _POOL = concurrent.futures.ProcessPoolExecutor(
                max_workers=int(os.environ.get("MATH_VERIFY_WORKERS", "8")),
                mp_context=multiprocessing.get_context(ctx) if ctx else None)
        pool = _POOL
    try:
        return bool(pool.submit(_math_verify_match, prediction, gold).result(timeout=3 * seconds + 5))
    except concurrent.futures.TimeoutError:
        _reset_pool()
        return False
    except Exception:
        return False


def _math_verify_match(prediction: str, gold: str) -> bool:
    """``math_verify`` equivalence of two extracted answers; a timeout counts as no match."""
    from math_verify import parse, verify  # optional dependency

    timeout = _verify_timeout()

    def _parse(text: str):
        boxed = f"\\boxed{{{text}}}"
        try:
            return parse(boxed, parsing_timeout=timeout)
        except TypeError:  # older math_verify without the knob
            return parse(boxed)

    try:
        gold_parsed, pred_parsed = _parse(gold), _parse(prediction)
        if not gold_parsed or not pred_parsed:
            return False
        try:
            return bool(verify(gold_parsed, pred_parsed, timeout_seconds=timeout))
        except TypeError:
            return bool(verify(gold_parsed, pred_parsed))
    except BaseException as exc:  # includes math_verify's TimeoutException
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return False


def answers_match(prediction: Optional[str], gold: str, grader: str = "auto") -> bool:
    """Whether an extracted answer equals the gold answer (see the module docstring)."""
    if grader not in GRADERS:
        raise ValueError(f"unknown math grader {grader!r} (expected one of {GRADERS})")
    if prediction is None:
        return False
    pred, ref = normalize_answer(prediction), normalize_answer(gold)
    if pred and pred == ref:
        return True
    gold_number = to_number(ref)
    if gold_number is not None and grader != "math_verify":
        pred_number = _number_of_prediction(pred)
        return pred_number is not None and pred_number == gold_number
    if grader == "builtin":
        return False
    if grader == "math_verify" or math_verify_available():
        if grader == "math_verify" and not math_verify_available():
            raise RuntimeError("--math_grader math_verify: the math_verify package is not "
                               "installed (pip install math-verify)")
        if threading.current_thread() is threading.main_thread():
            return _math_verify_match(prediction, gold)
        return _math_verify_match_isolated(prediction, gold)
    return False


def score_response(response: str, gold: str, *, grader: str = "auto",
                   format_penalty: float = 0.0) -> tuple[float, dict]:
    """``(reward, info)`` for one response: 1.0 correct, 0.0 wrong, ``-format_penalty`` no answer.

    ``info``: ``passed``, ``parsed_answer`` (``None`` when nothing was
    extracted), ``expected_answer`` and ``format_ok``.
    """
    parsed = extract_answer(response)
    passed = answers_match(parsed, gold, grader)
    if passed:
        reward = 1.0
    elif parsed is None:
        reward = -float(format_penalty)
    else:
        reward = 0.0
    return reward, {
        "passed": bool(passed),
        "parsed_answer": parsed,
        "expected_answer": str(gold),
        "format_ok": parsed is not None,
    }
