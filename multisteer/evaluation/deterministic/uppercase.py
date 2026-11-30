"""Uppercase-character coverage with strict compliance retained as a diagnostic."""

from multisteer.evaluation.base import Metric, metric
from multisteer.evaluation.models import MetricScore


def uppercase_score(text: str) -> MetricScore:
    letters = [char for char in text if char.isalpha()]
    fraction = sum(char.isupper() for char in letters) / len(letters) if letters else 0.0
    passed = bool(letters) and fraction == 1
    return MetricScore(
        value=fraction,
        success=passed,
        details={"passed": passed, "uppercase_fraction": fraction},
    )


@metric(name="uppercase", kind="attribute")
def uppercase() -> Metric:
    return Metric(lambda record: uppercase_score(record.response))
