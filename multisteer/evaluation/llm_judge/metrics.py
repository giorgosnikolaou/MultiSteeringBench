"""Configured judge metrics with explicit state and response-scoring methods."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from multisteer.evaluation.base import EvaluationContext, metric
from multisteer.evaluation.llm_judge.judges import (
    AttributeJudge,
    PairwiseJudge,
)
from multisteer.evaluation.models import MetricScore, ResponseRecord

PROMPTS = Path(__file__).with_name("prompts")
LOWERCASE_NOTE = "Both responses were converted to lowercase before judging. Ignore capitalization."


def _instructions(rubric_file: str | Path, common_file: str | Path) -> tuple[str, dict[str, Any]]:
    rubric = Path(rubric_file).read_text(encoding="utf-8").strip()
    common = Path(common_file).read_text(encoding="utf-8").strip()
    if not rubric or not common:
        raise ValueError("judge rubric and common instructions must be nonempty")
    return f"{common}\n\n{rubric}", {"rubric": rubric, "common": common}


@metric(name="pairwise_judge", kind="pairwise", axes=(1, 3))
class PairwiseJudgeMetric:
    def __init__(
        self,
        context: EvaluationContext,
        *,
        judge: Mapping[str, Any],
        rubric_file: str | Path,
        dimension: Literal["task_engagement", "language_quality"],
        common_file: str | Path = PROMPTS / "common.txt",
        reference: str | None = None,
        lowercase: bool = False,
    ) -> None:
        axes = {"task_engagement": 1, "language_quality": 3}
        if dimension not in axes or context.axis != axes[dimension]:
            raise ValueError("task_engagement requires axis 1; language_quality requires axis 3")
        instructions, self.metadata = _instructions(rubric_file, common_file)
        # The judge strongly penalizes all-caps text despite the rubric, which confounds
        # fluency with the uppercase attribute. Lowercasing both sides removes case from the
        # comparison in either direction.
        self.lowercase = lowercase
        if lowercase:
            instructions += f"\n\n{LOWERCASE_NOTE}"
            self.metadata["lowercase"] = True
        self.judge = PairwiseJudge(
            context.client(judge), instructions, dimension == "task_engagement"
        )
        # Each response is judged against the matched response of the reference condition:
        # the evaluation baseline unless another condition is named.
        self.reference = reference or context.baseline_id
        if reference is None:
            self.baselines = context.baselines
        elif reference in context.responses:
            self.baselines = context.responses[reference]
        else:
            raise ValueError(f"reference condition {reference!r} is missing")
        self.metadata["reference"] = self.reference

    def score(self, record: ResponseRecord) -> MetricScore:
        baseline = self.baselines.get(record.key)
        if baseline is None:
            return MetricScore(
                status="error", details={"error": f"missing matched {self.reference} response"}
            )
        if self.lowercase:
            record = record.model_copy(update={"response": record.response.lower()})
            baseline = baseline.model_copy(update={"response": baseline.response.lower()})
        return self.judge.score(record, baseline)


@metric(name="attribute_rating", kind="attribute")
class AttributeRatingMetric:
    def __init__(
        self,
        context: EvaluationContext,
        *,
        judge: Mapping[str, Any],
        rubric_file: str | Path,
        common_file: str | Path = PROMPTS / "common.txt",
        success_threshold: Literal[1, 2] = 2,
        record_evidence: bool = False,
    ) -> None:
        if success_threshold not in (1, 2):
            raise ValueError("success_threshold must be 1 or 2")
        if context.attribute is None:
            raise ValueError("attribute_rating requires an attribute")
        instructions, self.metadata = _instructions(rubric_file, common_file)
        self.judge = AttributeJudge(
            context.client(judge),
            instructions,
            context.attribute.description,
            record_evidence=record_evidence,
        )
        self.success_threshold = success_threshold
        self.metadata.update(success_definition=f"rating >= {success_threshold}")

    def score(self, record: ResponseRecord) -> MetricScore:
        outcome = self.judge.score(record)
        if outcome.value is None:
            return outcome
        return MetricScore(
            value=outcome.value,
            success=outcome.value >= self.success_threshold,
            details=outcome.details,
        )
