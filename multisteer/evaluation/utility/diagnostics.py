"""Response metadata diagnostics, separately selectable from utility measures."""

from typing import Literal

from multisteer.evaluation.base import Metric, metric
from multisteer.evaluation.deterministic.length import word_count
from multisteer.evaluation.models import MetricScore, ResponseRecord

type DiagnosticCheck = Literal["empty_response", "word_count", "output_tokens", "truncated"]


def _output_tokens(record: ResponseRecord) -> MetricScore:
    if record.output_tokens is None:
        return MetricScore(
            status="insufficient", details={"reason": "output token count unavailable"}
        )
    return MetricScore(value=float(record.output_tokens))


def _truncated(record: ResponseRecord) -> MetricScore:
    if record.finish_reason is None:
        return MetricScore(status="insufficient", details={"reason": "finish reason unavailable"})
    return MetricScore(
        value=float(record.finish_reason in {"length", "max_tokens", "max_new_tokens"})
    )


@metric(name="diagnostic", axes=(3,))
def diagnostic(*, check: DiagnosticCheck) -> Metric:
    match check:
        case "empty_response":
            return Metric(lambda record: MetricScore(value=float(not record.response.strip())))
        case "word_count":
            return Metric(lambda record: MetricScore(value=float(word_count(record.response))))
        case "output_tokens":
            return Metric(_output_tokens)
        case "truncated":
            return Metric(_truncated)
        case _:
            raise ValueError(f"unknown diagnostic check: {check}")
