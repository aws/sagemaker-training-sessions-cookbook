# coding=utf-8
# Copyright 2026 The Google Research Authors.
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""IFEval instruction checkers that explain their verdicts.

Adapted from Google Research's IFEval reference implementation
(https://github.com/google-research/google-research/tree/master/instruction_following_eval,
``instructions.py`` / ``instructions_util.py`` / ``evaluation_lib.py`` at
commit e6890f8, Apache-2.0; see ``THIRD_PARTY_NOTICES.md``). Changes from the
original:

* Each checker returns ``(ok, message)`` instead of ``bool``: on a failure the
  message names the violation with the measured value ("Response has 312
  words; it must have fewer than 300."), which on-policy self-distillation
  (SDPO) shows the teacher as feedback.
* Checkers are plain functions over explicit kwargs; the random-default
  ``build_description`` machinery (only used to *generate* prompts) is gone.
  A missing or malformed kwarg raises ``ValueError`` instead of being replaced
  by a random value. kwargs given as numeric strings are coerced to ``int``
  (the IFTrain rows of ``allenai/IF_multi_constraints_upto5`` store them so).
* No hard dependency on ``nltk`` / ``absl`` / ``immutabledict``. Word counts use
  ``re.findall(r"\\w+")`` (identical to the original ``RegexpTokenizer``).
  Sentence counts and the capital-word tokenizer use NLTK's Punkt models when
  ``nltk`` and its ``punkt_tab`` data are installed (as the reference does),
  and otherwise fall back to the reference's own regex sentence splitter and
  a regex word tokenizer; :func:`tokenizer_backend` reports which is active.
* ``langdetect`` is imported lazily, only by the three checkers that need it,
  and seeded (``DetectorFactory.seed = 0``) so verdicts are deterministic.
* Keyword regexes that do not compile (e.g. ``C++``) are matched literally
  instead of raising.

Public API: :func:`check` (strict), :func:`check_loose`, :func:`instructions_of`,
:data:`SUPPORTED_INSTRUCTIONS`. Covers all 25 IFEval instruction types.
"""

from __future__ import annotations

import ast
import collections
import functools
import json
import logging
import re
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

#: ``(instruction_id, ok, message)``; ``message`` is ``""`` when ``ok``.
CheckResult = tuple[str, bool, str]

_RELATIONS = ("less than", "at least")

_CONSTRAINED_RESPONSE_OPTIONS = (
    "My answer is yes.", "My answer is no.", "My answer is maybe.")

#: ISO 639-1 codes IFEval uses for ``language:response_language``.
LANGUAGE_CODES = {
    "en": "English", "es": "Spanish", "pt": "Portuguese", "ar": "Arabic",
    "hi": "Hindi", "fr": "French", "ru": "Russian", "de": "German",
    "ja": "Japanese", "it": "Italian", "bn": "Bengali", "uk": "Ukrainian",
    "th": "Thai", "ur": "Urdu", "ta": "Tamil", "te": "Telugu",
    "bg": "Bulgarian", "ko": "Korean", "pl": "Polish", "he": "Hebrew",
    "fa": "Persian", "vi": "Vietnamese", "ne": "Nepali", "sw": "Swahili",
    "kn": "Kannada", "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi",
    "ml": "Malayalam", "fi": "Finnish",
}

# kwargs that are integers (IFTrain stores some as numeric strings).
_INT_KWARGS = {
    "num_sentences", "num_placeholders", "num_bullets", "num_highlights",
    "num_sections", "num_paragraphs", "nth_paragraph", "num_words",
    "frequency", "let_frequency", "capital_frequency",
}


# ---------------------------------------------------------------------------
# Text utilities (instructions_util.py)
# ---------------------------------------------------------------------------

_ALPHABETS = "([A-Za-z])"
_PREFIXES = "(Mr|St|Mrs|Ms|Dr)[.]"
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
_STARTERS = (r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s"
             r"|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)")
_ACRONYMS = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
_WEBSITES = "[.](com|net|org|io|gov|edu|me)"
_DIGITS = "([0-9])"
_MULTIPLE_DOTS = r"\.{2,}"


def split_into_sentences(text: str) -> list[str]:
    """The reference's regex sentence splitter (used when Punkt is unavailable)."""
    text = " " + text + "  "
    text = text.replace("\n", " ")
    text = re.sub(_PREFIXES, "\\1<prd>", text)
    text = re.sub(_WEBSITES, "<prd>\\1", text)
    text = re.sub(_DIGITS + "[.]" + _DIGITS, "\\1<prd>\\2", text)
    text = re.sub(_MULTIPLE_DOTS, lambda m: "<prd>" * len(m.group(0)) + "<stop>", text)
    if "Ph.D" in text:
        text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + _ALPHABETS + "[.] ", " \\1<prd> ", text)
    text = re.sub(_ACRONYMS + " " + _STARTERS, "\\1<stop> \\2", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]" + _ALPHABETS + "[.]",
                  "\\1<prd>\\2<prd>\\3<prd>", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]", "\\1<prd>\\2<prd>", text)
    text = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, " \\1<stop> \\2", text)
    text = re.sub(" " + _SUFFIXES + "[.]", " \\1<prd>", text)
    text = re.sub(" " + _ALPHABETS + "[.]", " \\1<prd>", text)
    if "”" in text:
        text = text.replace(".”", "”.")
    if '"' in text:
        text = text.replace('."', '".')
    if "!" in text:
        text = text.replace('!"', '"!')
    if "?" in text:
        text = text.replace('?"', '"?')
    text = text.replace(".", ".<stop>")
    text = text.replace("?", "?<stop>")
    text = text.replace("!", "!<stop>")
    text = text.replace("<prd>", ".")
    sentences = [s.strip() for s in text.split("<stop>")]
    if sentences and not sentences[-1]:
        sentences = sentences[:-1]
    return sentences


@functools.lru_cache(maxsize=1)
def _punkt() -> Optional[Callable[[str], list[str]]]:
    """NLTK's English Punkt sentence tokenizer, or ``None`` when unavailable."""
    try:
        import nltk  # noqa: F401
    except ImportError:
        return None
    try:  # nltk >= 3.8.2 ships Punkt as ``punkt_tab`` data
        from nltk.tokenize import PunktTokenizer

        return PunktTokenizer("english").tokenize
    except Exception:  # noqa: BLE001 - missing data raises LookupError
        pass
    try:  # older nltk: the pickle the reference loads
        import nltk

        return nltk.data.load("tokenizers/punkt/english.pickle").tokenize
    except Exception:  # noqa: BLE001
        return None


def tokenizer_backend() -> str:
    """``"nltk-punkt"`` when sentence/word tokenization matches the reference, else ``"regex"``."""
    return "nltk-punkt" if _punkt() is not None else "regex"


def count_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def count_sentences(text: str) -> int:
    """Sentence count, never raising: Punkt first, then the reference regex, then a crude split.

    Punkt's sentence-boundary pattern backtracks catastrophically on the very long responses a
    64K reasoning budget produces, and in some environments aborts with
    ``TimeoutError: regular-expression match exceeded its 5.0s time limit``. That used to
    propagate out of validation and kill the whole eval or training step, so every backend is
    tried in turn and the last one cannot fail.
    """
    tokenize = _punkt()
    if tokenize is not None:
        try:
            return len(tokenize(text))
        except Exception as exc:  # noqa: BLE001 - regex timeout, bad data, anything
            logger.warning("Punkt sentence tokenizer failed (%s); falling back to the regex splitter",
                           type(exc).__name__)
    try:
        return len(split_into_sentences(text))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Regex sentence splitter failed (%s); counting terminators instead",
                       type(exc).__name__)
        return max(1, len(re.findall(r"[.!?]+(?:\s|$)", text)))


_WORD_RE = re.compile(r"\w+(?:[-'’]\w+)*|[^\w\s]")


def word_tokenize(text: str) -> list[str]:
    """``nltk.word_tokenize`` when Punkt is available, else a regex approximation."""
    if _punkt() is not None:
        try:
            import nltk

            return nltk.word_tokenize(text)
        except Exception:  # noqa: BLE001
            pass
    return _WORD_RE.findall(text)


@functools.lru_cache(maxsize=1)
def _langdetect():
    try:
        import langdetect
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "IFEval's language checks (language:response_language, "
            "change_case:english_capital / english_lowercase) need langdetect: "
            "pip install langdetect"
        ) from exc
    langdetect.DetectorFactory.seed = 0
    return langdetect


def langdetect_available() -> bool:
    try:
        _langdetect()
    except ImportError:
        return False
    return True


def _detect_language(text: str) -> Optional[str]:
    """ISO code, or ``None`` when langdetect cannot decide (counted as followed)."""
    langdetect = _langdetect()
    try:
        return langdetect.detect(text)
    except langdetect.LangDetectException:
        return None


def _search(pattern: str, text: str, *, word: bool = False) -> list:
    """``re.findall`` with IGNORECASE, matching ``pattern`` literally if it is not a valid regex."""
    try:
        compiled = re.compile(rf"\b{pattern}\b" if word else pattern, re.IGNORECASE)
    except re.error:
        escaped = re.escape(pattern)
        compiled = re.compile(rf"\b{escaped}\b" if word else escaped, re.IGNORECASE)
    return compiled.findall(text)


# ---------------------------------------------------------------------------
# kwargs helpers
# ---------------------------------------------------------------------------


def _need(kwargs: dict, name: str) -> Any:
    value = kwargs.get(name)
    if value is None or value == "":
        raise ValueError(f"missing kwarg {name!r}")
    return value


def _relation(kwargs: dict, name: str = "relation") -> str:
    rel = _need(kwargs, name)
    if rel not in _RELATIONS:
        raise ValueError(f"{name} must be one of {_RELATIONS}, got {rel!r}")
    return rel


def _compare(count: int, relation: str, threshold: int) -> bool:
    return count < threshold if relation == "less than" else count >= threshold


def _bound(relation: str, threshold: int) -> str:
    return f"fewer than {threshold}" if relation == "less than" else f"at least {threshold}"


def _times(n: int) -> str:
    return "1 time" if n == 1 else f"{n} times"


def _quote_list(items) -> str:
    return ", ".join(repr(str(i)) for i in items)


# ---------------------------------------------------------------------------
# Checkers: (response, **kwargs) -> (ok, message). One per IFEval instruction.
# ---------------------------------------------------------------------------


def _keywords_existence(value, *, keywords=None, **_):
    if not keywords:
        raise ValueError("missing kwarg 'keywords'")
    missing = [k for k in sorted(keywords) if not _search(k, value)]
    if missing:
        return False, f"Response is missing the required keyword(s) {_quote_list(missing)}."
    return True, ""


def _keywords_frequency(value, **kw):
    keyword, freq, rel = _need(kw, "keyword"), _need(kw, "frequency"), _relation(kw)
    n = len(_search(keyword, value))
    if _compare(n, rel, freq):
        return True, ""
    return False, (f"The keyword {keyword!r} appears {_times(n)}; it must appear "
                   f"{_bound(rel, freq)} times.")


def _forbidden_words(value, *, forbidden_words=None, **_):
    if not forbidden_words:
        raise ValueError("missing kwarg 'forbidden_words'")
    found = [w for w in sorted(set(forbidden_words)) if _search(w, value, word=True)]
    if found:
        return False, f"Response contains the forbidden word(s) {_quote_list(found)}."
    return True, ""


def _letter_frequency(value, **kw):
    letter = str(_need(kw, "letter")).strip().lower()
    # The reference replaces a non-letter (one IFEval prompt asks for '#') with
    # a random letter, making that verdict random; count the character asked for.
    if len(letter) != 1:
        raise ValueError(f"letter must be a single character, got {letter!r}")
    freq, rel = _need(kw, "let_frequency"), _relation(kw, "let_relation")
    n = collections.Counter(value.lower())[letter]
    if _compare(n, rel, freq):
        return True, ""
    return False, (f"The letter {letter!r} appears {_times(n)}; it must appear "
                   f"{_bound(rel, freq)} times.")


def _response_language(value, **kw):
    language = _need(kw, "language")
    detected = _detect_language(value)
    if detected is None or detected == language:
        return True, ""
    want = LANGUAGE_CODES.get(language, language)
    got = LANGUAGE_CODES.get(detected, detected)
    return False, (f"Response is written in {got} ({detected!r}, detected); the entire "
                   f"response must be in {want} ({language!r}).")


def _number_sentences(value, **kw):
    num, rel = _need(kw, "num_sentences"), _relation(kw)
    n = count_sentences(value)
    if _compare(n, rel, num):
        return True, ""
    return False, f"Response has {n} sentences; it must have {_bound(rel, num)}."


def _number_paragraphs(value, **kw):
    num = _need(kw, "num_paragraphs")
    paragraphs = re.split(r"\s?\*\*\*\s?", value)
    n = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index == 0 or index == len(paragraphs) - 1:
                n -= 1
            else:
                return False, ("Response has an empty paragraph between two *** "
                               "dividers; paragraphs must be separated by exactly one ***.")
    if n == num:
        return True, ""
    return False, (f"Response has {n} paragraph(s) separated by the markdown divider "
                   f"***; it must have exactly {num}.")


def _number_words(value, **kw):
    num, rel = _need(kw, "num_words"), _relation(kw)
    n = count_words(value)
    if _compare(n, rel, num):
        return True, ""
    return False, f"Response has {n} words; it must have {_bound(rel, num)}."


def _nth_paragraph_first_word(value, **kw):
    num = _need(kw, "num_paragraphs")
    nth = _need(kw, "nth_paragraph")
    want = str(_need(kw, "first_word")).lower()
    paragraphs = re.split(r"\n\n", value)
    n = sum(1 for p in paragraphs if p.strip())
    if nth > n:
        return False, (f"Response has {n} paragraph(s) separated by blank lines, so "
                       f"there is no paragraph {nth}; it must have exactly {num} "
                       f"with paragraph {nth} starting with {want!r}.")
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False, f"Paragraph {nth} is empty; it must start with {want!r}."
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    first = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        first += letter.lower()
    problems = []
    if n != num:
        problems.append(f"Response has {n} paragraph(s) separated by blank lines; "
                        f"it must have exactly {num}.")
    if first != want:
        problems.append(f"Paragraph {nth} starts with {first!r}; it must start with {want!r}.")
    return (not problems), " ".join(problems)


def _number_placeholders(value, **kw):
    num = _need(kw, "num_placeholders")
    n = len(re.findall(r"\[.*?\]", value))
    if n >= num:
        return True, ""
    return False, (f"Response has {n} placeholder(s) in square brackets like [address]; "
                   f"it must have at least {num}.")


def _postscript(value, **kw):
    marker = str(_need(kw, "postscript_marker"))
    low = value.lower()
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + marker.lower() + r".*$"
    if re.findall(pattern, low, flags=re.MULTILINE):
        return True, ""
    return False, f"Response has no postscript starting with {marker!r}."


def _number_bullet_lists(value, **kw):
    num = _need(kw, "num_bullets")
    stars = re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", value, flags=re.MULTILINE)
    n = len(stars) + len(dashes)
    if n == num:
        return True, ""
    return False, (f"Response has {n} markdown bullet point(s) ('* ' or '- ' lines); "
                   f"it must have exactly {num}.")


def _constrained_response(value, **_):
    stripped = value.strip()
    if any(option in stripped for option in _CONSTRAINED_RESPONSE_OPTIONS):
        return True, ""
    return False, ("Response does not contain one of the required options "
                   f"{_quote_list(_CONSTRAINED_RESPONSE_OPTIONS)}.")


def _number_highlighted_sections(value, **kw):
    num = _need(kw, "num_highlights")
    n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", value) if h.strip("*").strip())
    n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", value)
             if h.removeprefix("**").removesuffix("**").strip())
    if n >= num:
        return True, ""
    return False, (f"Response has {n} highlighted section(s) in markdown like "
                   f"*highlighted section*; it must have at least {num}.")


def _multiple_sections(value, **kw):
    splitter = str(_need(kw, "section_spliter")).strip()
    num = _need(kw, "num_sections")
    n = len(re.split(r"\s?" + splitter + r"\s?\d+\s?", value)) - 1
    if n >= num:
        return True, ""
    return False, (f"Response has {n} section(s) marked '{splitter} X'; it must have "
                   f"at least {num}.")


def _json_format(value, **_):
    stripped = (value.strip().removeprefix("```json").removeprefix("```Json")
                .removeprefix("```JSON").removeprefix("```").removesuffix("```").strip())
    try:
        json.loads(stripped)
    except ValueError as exc:
        return False, f"Response is not valid JSON ({exc})."
    return True, ""


def _title(value, **_):
    for title in re.findall(r"<<[^\n]+>>", value):
        if title.lstrip("<").rstrip(">").strip():
            return True, ""
    return False, "Response has no title wrapped in double angular brackets, like <<title>>."


def _two_responses(value, **_):
    valid = []
    parts = value.split("******")
    for index, part in enumerate(parts):
        if not part.strip():
            if index not in (0, len(parts) - 1):
                return False, "Response has an empty response between two ****** separators."
        else:
            valid.append(part)
    if len(valid) != 2:
        return False, (f"Response has {len(valid)} response(s) separated by ******; "
                       "it must have exactly 2.")
    if valid[0].strip() == valid[1].strip():
        return False, "The two responses separated by ****** are identical; they must differ."
    return True, ""


def _repeat_prompt(value, **kw):
    prompt = str(_need(kw, "prompt_to_repeat"))
    if value.strip().lower().startswith(prompt.strip().lower()):
        return True, ""
    return False, ("Response does not begin by repeating the request word for word "
                   f"(expected it to start with {prompt.strip()[:80]!r}).")


def _end_checker(value, **kw):
    phrase = str(_need(kw, "end_phrase")).strip()
    tail = value.strip().strip('"').lower()
    if tail.endswith(phrase.lower()):
        return True, ""
    return False, (f"Response must end with the exact phrase {phrase!r}, but it ends with "
                   f"{value.strip()[-len(phrase) - 20:]!r}.")


def _capital_word_frequency(value, **kw):
    freq, rel = _need(kw, "capital_frequency"), _relation(kw, "capital_relation")
    n = sum(1 for w in word_tokenize(value) if w.isupper())
    if _compare(n, rel, freq):
        return True, ""
    return False, (f"Response has {n} words in all capital letters; it must have "
                   f"{_bound(rel, freq)}.")


def _english_capital(value, **_):
    if not value.isupper():
        n = sum(1 for c in value if c.islower())
        return False, (f"Response has {n} lowercase letter(s); the entire response must "
                       "be in English capital letters.")
    detected = _detect_language(value)
    if detected not in (None, "en"):
        return False, f"Response is detected as {detected!r}, not English ('en')."
    return True, ""


def _english_lowercase(value, **_):
    if not value.islower():
        n = sum(1 for c in value if c.isupper())
        return False, (f"Response has {n} capital letter(s); the entire response must be "
                       "in English lowercase letters.")
    detected = _detect_language(value)
    if detected not in (None, "en"):
        return False, f"Response is detected as {detected!r}, not English ('en')."
    return True, ""


def _no_comma(value, **_):
    n = value.count(",")
    if n == 0:
        return True, ""
    return False, f"Response contains {n} comma(s); it must contain none."


def _quotation(value, **_):
    stripped = value.strip()
    if len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"':
        return True, ""
    return False, "Response is not wrapped in double quotation marks."


_CHECKERS: dict[str, Callable[..., tuple[bool, str]]] = {
    "keywords:existence": _keywords_existence,
    "keywords:frequency": _keywords_frequency,
    "keywords:forbidden_words": _forbidden_words,
    "keywords:letter_frequency": _letter_frequency,
    "language:response_language": _response_language,
    "length_constraints:number_sentences": _number_sentences,
    "length_constraints:number_paragraphs": _number_paragraphs,
    "length_constraints:number_words": _number_words,
    "length_constraints:nth_paragraph_first_word": _nth_paragraph_first_word,
    "detectable_content:number_placeholders": _number_placeholders,
    "detectable_content:postscript": _postscript,
    "detectable_format:number_bullet_lists": _number_bullet_lists,
    "detectable_format:constrained_response": _constrained_response,
    "detectable_format:number_highlighted_sections": _number_highlighted_sections,
    "detectable_format:multiple_sections": _multiple_sections,
    "detectable_format:json_format": _json_format,
    "detectable_format:title": _title,
    "combination:two_responses": _two_responses,
    "combination:repeat_prompt": _repeat_prompt,
    "startend:end_checker": _end_checker,
    "change_case:capital_word_frequency": _capital_word_frequency,
    "change_case:english_capital": _english_capital,
    "change_case:english_lowercase": _english_lowercase,
    "punctuation:no_comma": _no_comma,
    "startend:quotation": _quotation,
}

#: The 25 IFEval instruction ids this module checks.
SUPPORTED_INSTRUCTIONS = frozenset(_CHECKERS)

#: Instructions whose checker needs ``langdetect``.
LANGDETECT_INSTRUCTIONS = frozenset({
    "language:response_language",
    "change_case:english_capital",
    "change_case:english_lowercase",
})


# ---------------------------------------------------------------------------
# Rows -> instructions
# ---------------------------------------------------------------------------


def _clean_kwargs(kwargs: Optional[dict]) -> dict:
    """Drop ``None`` values (HF stores every key per row) and coerce int-valued kwargs."""
    out = {}
    for key, value in (kwargs or {}).items():
        if value is None:
            continue
        if key in _INT_KWARGS and not isinstance(value, int):
            try:
                value = int(str(value).strip())
            except ValueError as exc:
                raise ValueError(f"kwarg {key!r} must be an integer, got {value!r}") from exc
        out[key] = value
    return out


def _parse_ground_truth(ground_truth: Any) -> dict:
    """IFTrain's ``ground_truth``: a (Python-literal) string of ``[{instruction_id, kwargs}]``."""
    if isinstance(ground_truth, str):
        try:
            ground_truth = ast.literal_eval(ground_truth)
        except (ValueError, SyntaxError):
            ground_truth = json.loads(ground_truth)
    if isinstance(ground_truth, list):
        if len(ground_truth) != 1:
            raise ValueError(f"expected one ground-truth entry, got {len(ground_truth)}")
        ground_truth = ground_truth[0]
    ids = ground_truth.get("instruction_id") or ground_truth.get("instruction_id_list")
    return {"instruction_id_list": list(ids), "kwargs": list(ground_truth.get("kwargs") or [])}


def instructions_of(row: Any) -> list[tuple[str, dict]]:
    """``[(instruction_id, kwargs)]`` for a row in any supported shape.

    Accepts an IFEval row (``instruction_id_list`` + ``kwargs``), an IFTrain row
    (``ground_truth``), or an env row whose ``answer`` holds either of those.
    """
    spec = row
    if isinstance(row, dict) and "instruction_id_list" not in row:
        if isinstance(row.get("answer"), dict):
            spec = row["answer"]
        elif "ground_truth" in row:
            spec = _parse_ground_truth(row["ground_truth"])
    if not isinstance(spec, dict) or "instruction_id_list" not in spec:
        raise ValueError("row has no instruction_id_list / ground_truth")
    ids = list(spec["instruction_id_list"])
    kwargs = list(spec.get("kwargs") or [])
    kwargs += [{}] * (len(ids) - len(kwargs))
    return [(iid, _clean_kwargs(kw)) for iid, kw in zip(ids, kwargs)]


def _check_one(instruction_id: str, kwargs: dict, response: str) -> tuple[bool, str]:
    checker = _CHECKERS.get(instruction_id)
    if checker is None:
        raise ValueError(f"unsupported instruction {instruction_id!r}")
    if not response.strip():
        return False, "Response is empty."
    try:
        return checker(response, **kwargs)
    except ValueError:
        raise  # a malformed kwarg is a config bug, not a response the model got wrong
    except Exception as exc:  # noqa: BLE001
        # A checker that blows up (regex backtracking on a 60K-token response, a tokenizer
        # tripping on odd unicode) must not take the run down with it: score the constraint as
        # unmet and say why, so the rollout is still usable and the cause is visible in the log.
        logger.warning("IFEval checker %s raised %s; scoring the constraint as unmet",
                       instruction_id, type(exc).__name__)
        return False, f"Checker {instruction_id} could not run ({type(exc).__name__})."


def check(prompt_row: Any, response: str) -> list[CheckResult]:
    """Strict IFEval check of ``response`` against every instruction of ``prompt_row``.

    Returns ``[(instruction_id, ok, message)]`` in the row's order; ``message``
    describes the violation (with the measured value) and is ``""`` when
    ``ok``. Raises ``ValueError`` for an unsupported instruction or bad kwargs.
    """
    return [(iid, *_check_one(iid, kw, response)) for iid, kw in instructions_of(prompt_row)]


def loose_variants(response: str) -> list[str]:
    """The reference's 8 loose-evaluation variants: drop the first/last line and/or ``*``."""
    lines = response.split("\n")
    remove_first = "\n".join(lines[1:]).strip()
    remove_last = "\n".join(lines[:-1]).strip()
    remove_both = "\n".join(lines[1:-1]).strip()
    variants = [response, remove_first, remove_last, remove_both]
    return [response, response.replace("*", ""), remove_first, remove_last, remove_both,
            *(v.replace("*", "") for v in variants[1:])]


def check_loose(prompt_row: Any, response: str) -> list[CheckResult]:
    """Loose IFEval check: an instruction is followed if any :func:`loose_variants` follows it.

    A failure carries the strict message (about the response as written).
    """
    variants = loose_variants(response)
    results = []
    for iid, kw in instructions_of(prompt_row):
        ok, message = _check_one(iid, kw, response)
        if not ok:
            for variant in variants[1:]:
                if variant.strip() and _check_one(iid, kw, variant)[0]:
                    ok, message = True, ""
                    break
        results.append((iid, ok, message))
    return results
