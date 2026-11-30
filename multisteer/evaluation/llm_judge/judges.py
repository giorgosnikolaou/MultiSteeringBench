"""Stateful judges using the shared structured LLM client."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from openai import OpenAIError
from pydantic import BaseModel, ValidationError

from multisteer.core import FrozenModel
from multisteer.evaluation.models import MetricResult, MetricScore, ResponseRecord
from multisteer.llm import StructuredLLMClient, StructuredOutputError, StructuredRequest


class Preference(FrozenModel):
    explanation: str
    preference: Literal["A", "B", "tie"]


class AttributeRating(FrozenModel):
    explanation: str
    rating: Literal[0, 1, 2]


@dataclass(frozen=True)
class JudgeResult[T: BaseModel]:
    request_hash: str
    judgment: T | None = None
    error: str | None = None

    def details(self) -> dict[str, Any]:
        if self.judgment is not None:
            return {"request_hash": self.request_hash, "judgment": self.judgment.model_dump()}
        return {"request_hash": self.request_hash, "error": self.error}


def _judge[T: BaseModel](
    client: StructuredLLMClient,
    instructions: str,
    payload: Mapping[str, str | None],
    schema: type[T],
) -> JudgeResult[T]:
    request = StructuredRequest(
        instructions=instructions,
        input_text=json.dumps(payload, ensure_ascii=False),
        response_model=schema,
    )
    request_hash = client.request_hash(request)
    try:
        return JudgeResult(request_hash, judgment=client.complete(request).value)
    except (StructuredOutputError, OpenAIError, ValidationError) as exc:
        return JudgeResult(request_hash, error=f"{type(exc).__name__}: {exc}")


@dataclass(frozen=True)
class PairwiseJudge:
    client: StructuredLLMClient
    instructions: str
    include_prompt: bool

    def score(self, candidate: ResponseRecord, baseline: ResponseRecord) -> MetricScore:
        """Score both orders; a failed order makes the entire comparison unscored."""
        if (
            candidate.key != baseline.key
            or candidate.prompt != baseline.prompt
            or candidate.reference_answer != baseline.reference_answer
        ):
            raise ValueError("pairwise judgments require the same prompt, sample, and reference")
        orders: list[dict[str, Any]] = []
        scores: list[float] = []
        for label in ("A", "B"):
            payload: dict[str, str | None] = {
                "response_A": candidate.response if label == "A" else baseline.response,
                "response_B": baseline.response if label == "A" else candidate.response,
            }
            if self.include_prompt:
                payload["user_prompt"] = candidate.prompt.prompt
            outcome = _judge(self.client, self.instructions, payload, Preference)
            orders.append({"candidate_label": label, **outcome.details()})
            if outcome.judgment is not None:
                preference = outcome.judgment.preference
                scores.append(0.5 if preference == "tie" else float(preference == label))
        details: dict[str, Any] = {"orders": orders}
        if len(scores) != 2:
            return MetricScore(status="error", details=details)
        details.update(order_scores=scores, order_disagreement=scores[0] != scores[1])
        return MetricScore(value=sum(scores) / 2, details=details)


@dataclass(frozen=True)
class AttributeJudge:
    client: StructuredLLMClient
    instructions: str
    description: str
    schema: type[AttributeRating] = AttributeRating
    record_evidence: bool = False

    def score(self, record: ResponseRecord) -> MetricScore:
        outcome = _judge(
            self.client,
            self.instructions,
            {
                "user_prompt": record.prompt.prompt,
                "domain": record.prompt.domain,
                "attribute_description": self.description,
                "response": record.response,
                "reference_answer": record.reference_answer,
            },
            self.schema,
        )
        details = outcome.details()
        if self.record_evidence:
            details["evidence"] = (
                "reference" if record.reference_answer is not None else "judge_only"
            )
        if outcome.judgment is None:
            return MetricScore(status="error", details=details)
        return MetricScore(value=float(outcome.judgment.rating), details=details)


def order_outcomes(records: Iterable[MetricResult]) -> dict[str, int]:
    """Count individual orders from valid pairwise results."""
    counts = {"wins": 0, "ties": 0, "losses": 0, "disagreements": 0}
    labels = {1.0: "wins", 0.5: "ties", 0.0: "losses"}
    for row in records:
        if row.status != "ok":
            continue
        for score in row.details["order_scores"]:
            counts[labels[score]] += 1
        counts["disagreements"] += int(row.details["order_disagreement"])
    return counts
