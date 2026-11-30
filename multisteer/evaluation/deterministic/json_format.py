"""Strict JSON parsing with support for one standalone ``json`` code fence."""

import json
from typing import Never

from multisteer.evaluation.base import Metric, binary_outcome, metric
from multisteer.evaluation.models import MetricScore


def _reject_constant(value: str) -> Never:
    raise ValueError(f"nonstandard JSON constant: {value}")


def _candidate(text: str) -> tuple[str, str]:
    """Return raw JSON or the body of one complete standalone ``json`` fence."""
    stripped = text.strip()
    lines = stripped.splitlines()
    if (
        len(lines) >= 3
        and lines[0].strip().casefold() == "```json"
        and lines[-1].strip() == "```"
    ):
        return "\n".join(lines[1:-1]), "json_fence"
    return stripped, "raw"


def json_score(text: str) -> MetricScore:
    candidate, representation = _candidate(text)
    try:
        json.loads(candidate, parse_constant=_reject_constant)
        return binary_outcome(True, representation=representation)
    except (ValueError, RecursionError) as exc:
        return binary_outcome(False, reason=str(exc), representation=representation)


@metric(name="json", kind="attribute")
def json_format() -> Metric:
    return Metric(lambda record: json_score(record.response))
