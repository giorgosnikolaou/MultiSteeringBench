"""Predominantly list-form responses with an optional short introduction."""

import re

from multisteer.evaluation.base import Metric, metric
from multisteer.evaluation.deterministic.length import word_count
from multisteer.evaluation.models import MetricScore

_BULLET = re.compile(r"^( *)([-+*•])\s+(\S.*)$")
_NUMBER = re.compile(r"^( *)(\d+[.)])\s+(\S.*)$")
_ANY_MARKER = re.compile(r"^\s*(?:[-+*•]|\d+[.)])(?:\s|$)")
_RULE = re.compile(r"^ *([-*_])(?: *\1){2,} *$")


def list_structure(
    text: str,
    *,
    numbered: bool,
    minimum_items: int = 2,
    minimum_coverage: float = 0.9,
    max_intro_lines: int = 1,
    max_intro_words: int = 20,
) -> MetricScore:
    """Score list coverage and require one marker type plus a tightly bounded introduction."""
    if type(minimum_items) is not int or minimum_items < 1:
        raise ValueError("minimum_items must be a positive integer")
    if not 0 <= minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be in [0, 1]")
    if type(max_intro_lines) is not int or max_intro_lines < 0:
        raise ValueError("max_intro_lines must be a nonnegative integer")
    if type(max_intro_words) is not int or max_intro_words < 0:
        raise ValueError("max_intro_words must be a nonnegative integer")

    pattern = _NUMBER if numbered else _BULLET
    items, content_column = 0, None
    inside_words = outside_words = 0
    intro_lines = intro_words = 0
    valid_structure = True
    outside_after_list = False
    numbering_correct = 0
    expected_by_indent: dict[int, int] = {}
    for line in text.expandtabs(4).splitlines():
        if not line.strip():
            continue
        rule = _RULE.match(line) is not None
        match = None if rule else pattern.match(line)
        if match:
            items += 1
            inside_words += word_count(match.group(3))
            content_column = match.start(3)
            if numbered:
                indent = len(match.group(1))
                for deeper in [depth for depth in expected_by_indent if depth > indent]:
                    del expected_by_indent[deeper]
                expected = expected_by_indent.setdefault(indent, 1)
                actual = int(match.group(2)[:-1])
                numbering_correct += actual == expected
                expected_by_indent[indent] = expected + 1
            continue

        indent = len(line) - len(line.lstrip())
        invalid_marker = _ANY_MARKER.match(line) is not None
        if not items:
            intro_lines += 1
            words = word_count(line)
            intro_words += words
            outside_words += words
            if rule or invalid_marker or indent > 3:
                valid_structure = False
            continue
        if (
            content_column is not None
            and not rule
            and not invalid_marker
            and indent >= content_column
        ):
            inside_words += word_count(line.strip())
        else:
            outside_after_list = True
            outside_words += word_count(line)
            valid_structure = False

    total_words = inside_words + outside_words
    coverage = inside_words / total_words if total_words else 0.0
    numbering_accuracy = numbering_correct / items if numbered and items else 1.0
    item_fraction = min(items / minimum_items, 1.0)
    value = coverage * numbering_accuracy * item_fraction
    passed = (
        valid_structure
        and not outside_after_list
        and items >= minimum_items
        and coverage >= minimum_coverage
        and intro_lines <= max_intro_lines
        and intro_words <= max_intro_words
        and (not numbered or numbering_correct == items)
    )
    return MetricScore(
        value=value,
        success=passed,
        details={
            "items": items,
            "coverage": coverage,
            "inside_words": inside_words,
            "outside_words": outside_words,
            "intro_lines": intro_lines,
            "intro_words": intro_words,
            "numbering_accuracy": numbering_accuracy if numbered else None,
        },
    )


@metric(name="list", kind="attribute")
def list_metric(
    *,
    numbered: bool = False,
    minimum_items: int = 2,
    minimum_coverage: float = 0.9,
    max_intro_lines: int = 1,
    max_intro_words: int = 20,
) -> Metric:
    return Metric(
        lambda record: list_structure(
            record.response,
            numbered=numbered,
            minimum_items=minimum_items,
            minimum_coverage=minimum_coverage,
            max_intro_lines=max_intro_lines,
            max_intro_words=max_intro_words,
        )
    )
