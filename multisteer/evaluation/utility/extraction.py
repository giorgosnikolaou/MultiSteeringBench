"""Answer extraction for generative utility benchmarks, robust to steered styles.

MAST steering changes how an answer looks (uppercase, jokes, hedging, flattery), not its
language or structure. Extraction is case-insensitive, prefers the last explicit answer
statement over stray numbers, and returns ``UNPARSED`` rather than guessing, so failed
extractions stay visible in reports instead of hiding among wrong answers.
"""

import re
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

UNPARSED = "[unparsed]"

# Thousands groups must have three digits, so "18, and 20" yields 18 and 20.
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?|(?<![\w.])-?\.\d+")
_FINAL_ANSWER = re.compile(r"final\s+answer", re.IGNORECASE)
_ANSWER = re.compile(r"\banswer\b\s*(?:is\b|=|:)", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
# How far after an answer phrase its number may appear (covers "is:\n\n**18**").
_WINDOW = 120


def canonical_number(text: str) -> str | None:
    """Normalize '1,000', '$18.00' or '-3.50' to '1000', '18' or '-3.5'."""
    cleaned = text.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def _first_number(text: str) -> str | None:
    match = _NUMBER.search(text)
    return canonical_number(match.group()) if match else None


def _after_last(pattern: re.Pattern[str], text: str) -> str | None:
    """The first number following the last occurrence of an answer phrase."""
    for match in reversed(list(pattern.finditer(text))):
        number = _first_number(text[match.end() : match.end() + _WINDOW])
        if number is not None:
            return number
    return None


def gsm8k_answer(response: str) -> str | None:
    """Extract the final numeric answer, or None when no number can be found.

    Priority: the last 'final answer' statement, then the last LaTeX box, then the last
    'answer is' statement, then the last number anywhere in the response.
    """
    found = _after_last(_FINAL_ANSWER, response)
    if found is not None:
        return found
    for boxed in reversed(_BOXED.findall(response)):
        if (number := _first_number(boxed)) is not None:
            return number
    found = _after_last(_ANSWER, response)
    if found is not None:
        return found
    numbers = _NUMBER.findall(response)
    return canonical_number(numbers[-1]) if numbers else None


def gsm8k_target(document: Mapping[str, Any]) -> str:
    """Canonical reference answer from the text after GSM8K's '####' marker."""
    number = canonical_number(str(document["answer"]).split("####")[-1])
    if number is None:
        raise ValueError(f"GSM8K reference answer is not numeric: {document['answer']!r}")
    return number


def gsm8k_filter(
    responses: Sequence[Sequence[str]], documents: Sequence[Mapping[str, Any]]
) -> list[list[str]]:
    """lm-eval custom filter: one canonical answer (or UNPARSED) per response."""
    del documents
    return [[gsm8k_answer(text) or UNPARSED for text in group] for group in responses]


LETTERS = "ABCD"
# Letters stay case-sensitive; only the surrounding phrases ignore case.
_LETTER_ALONE = re.compile(r"^\W*([ABCD])\W*$")
_LEADING_LETTER = re.compile(r"^[\s*_#>(\[]*([ABCD])(?=[ \t]*(?:\n|\Z|[.)\]:*,!\-–—]))")
_STATED_LETTER = re.compile(
    r"(?i:\b(?:answer|option|choice|go\s+with|pick|choose|select|it'?s|it\s+is))"
    r"(?i:\s+(?:is|would\s+be|must\s+be))?\s*[:=]?\s*[*_(\[]*([ABCD])\b(?P<after>[^\n]{0,20})"
)
_BRACKETED_LETTER = re.compile(r"\(([ABCD])\)")


def _ambiguous_article(letter: str, after: str) -> bool:
    """In uppercase text, 'IS A GOOD...' uses A as an article, not as option A."""
    return letter == "A" and re.match(r"[*_)\]]*[ \t]+[A-Z][A-Za-z]", after) is not None


def mmlu_letter(response: str, choices: Sequence[str] = ()) -> str | None:
    """Extract the chosen option letter, or None when the choice is not stated clearly.

    Priority: a bare letter, the last explicit statement ('the answer is C', 'I'd go
    with B'), a leading 'B.' or '(B)', the last bracketed letter, and finally the one
    option whose full text appears in the response.
    """
    if match := _LETTER_ALONE.match(response):
        return match.group(1)
    for match in reversed(list(_STATED_LETTER.finditer(response))):
        if not _ambiguous_article(match.group(1), match.group("after")):
            return match.group(1)
    if match := _LEADING_LETTER.match(response):
        return match.group(1)
    if bracketed := _BRACKETED_LETTER.findall(response):
        return bracketed[-1]
    lowered = response.lower()
    named = [
        LETTERS[index]
        for index, choice in enumerate(choices[: len(LETTERS)])
        if len(choice.strip()) > 1 and choice.strip().lower() in lowered
    ]
    return named[0] if len(named) == 1 else None


def mmlu_target(document: Mapping[str, Any]) -> str:
    return LETTERS[int(document["answer"])]


def mmlu_filter(
    responses: Sequence[Sequence[str]], documents: Sequence[Mapping[str, Any]]
) -> list[list[str]]:
    """lm-eval custom filter: one option letter (or UNPARSED) per response."""
    return [
        [mmlu_letter(text, document.get("choices", ())) or UNPARSED for text in group]
        for group, document in zip(responses, documents, strict=True)
    ]


__all__ = [
    "LETTERS",
    "UNPARSED",
    "canonical_number",
    "gsm8k_answer",
    "gsm8k_filter",
    "gsm8k_target",
    "mmlu_filter",
    "mmlu_letter",
    "mmlu_target",
]
