"""Saved response and metric contracts, independent of generation and extraction."""

from typing import Annotated, Any, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from multisteer.core import FrozenModel, Identifier
from multisteer.data.datasets.models import AffordanceRecord

Text = Annotated[str, StringConstraints(strip_whitespace=False)]
type Axis = Literal[1, 2, 3]
type MetricStatus = Literal["ok", "error", "ineligible", "insufficient"]
type ResponseKey = tuple[str, int]


class Condition(FrozenModel):
    id: Identifier
    targeted_attributes: tuple[Identifier, ...] = ()
    # Record method artifact identity, scales, sites, token scope, etc. here.
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def unique_attributes(self) -> Self:
        if len(set(self.targeted_attributes)) != len(self.targeted_attributes):
            raise ValueError("targeted_attributes must be unique")
        return self


class ResponseRecord(FrozenModel):
    prompt: AffordanceRecord
    condition_id: Identifier
    response: Text
    sample_id: int = Field(default=0, ge=0)
    reference_answer: Text | None = None
    finish_reason: str | None = None
    output_tokens: int | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def key(self) -> ResponseKey:
        return self.prompt.prompt_id, self.sample_id


class EvaluationInput(FrozenModel):
    conditions: tuple[Condition, ...] = Field(min_length=1)
    responses: tuple[ResponseRecord, ...] = Field(min_length=1)
    # Dataset revision/fingerprint/split, model/tokenizer revisions, generation settings.
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def consistent_records(self) -> Self:
        ids = {condition.id for condition in self.conditions}
        if len(ids) != len(self.conditions):
            raise ValueError("condition IDs must be unique")
        seen: set[tuple[str, str, int]] = set()
        prompts: dict[str, AffordanceRecord] = {}
        references: dict[ResponseKey, str | None] = {}
        for record in self.responses:
            key = (record.condition_id, *record.key)
            if record.condition_id not in ids or key in seen:
                raise ValueError(f"unknown condition or duplicate response: {key}")
            seen.add(key)
            if prompts.setdefault(record.prompt.prompt_id, record.prompt) != record.prompt:
                raise ValueError("the same prompt ID must have identical text and metadata")
            if (
                references.setdefault(record.key, record.reference_answer)
                != record.reference_answer
            ):
                raise ValueError("matched responses must have identical reference answers")
        return self


class MetricScore(FrozenModel):
    """A scorer's outcome before attaching observation and metric identifiers."""

    status: MetricStatus = "ok"
    value: float | None = Field(default=None, allow_inf_nan=False)
    success: bool | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_outcome(self) -> Self:
        if self.status == "ok" and self.value is None:
            raise ValueError("successful metrics require a numeric value")
        if self.status != "ok" and (self.value is not None or self.success is not None):
            raise ValueError("unscored metrics cannot carry a value or success")
        return self


class MetricResult(MetricScore):
    prompt_id: Identifier
    sample_id: int = Field(ge=0)
    condition_id: Identifier
    axis: Axis
    metric: Identifier
    handler: Identifier | None = None
    attribute_id: str | None = None

    @property
    def key(self) -> ResponseKey:
        return self.prompt_id, self.sample_id


class ReportingConfig(FrozenModel):
    label: Identifier | None = None
    units: Identifier = "fraction"
    direction: Literal["higher", "lower", "neutral"] = "higher"


class MetricConfig(FrozenModel):
    handler: Identifier
    axis: Axis
    attribute: Identifier | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)

    @model_validator(mode="after")
    def valid_handler(self) -> Self:
        from multisteer.evaluation.registry import METRICS

        METRICS.validate(self.handler, self.args)
        definition = METRICS.definition(self.handler)
        if self.axis not in definition.axes:
            raise ValueError(f"{self.handler} requires axis {definition.axes}")
        if (definition.kind == "attribute") != (self.attribute is not None):
            raise ValueError("attribute must be set only for attribute metrics")
        return self


class BootstrapConfig(FrozenModel):
    samples: int = Field(default=2000, ge=0)
    seed: int = 8


class EvaluationConfig(FrozenModel):
    metrics: dict[Identifier, MetricConfig] = Field(min_length=1)
    baseline_id: Identifier = "unsteered"
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)
    workers: int = Field(default=4, gt=0)


class MetricOutput(FrozenModel):
    metric: Identifier
    records: tuple[MetricResult, ...] = ()
    # Benchmark handlers can retain native task aggregates and complete harness artifacts.
    summary: tuple[dict[str, Any], ...] = ()
    artifacts: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationReport(FrozenModel):
    outputs: dict[str, MetricOutput]
    summary: tuple[dict[str, Any], ...]
    resolved_config: EvaluationConfig
    judge_statistics: dict[str, dict[str, int]] = Field(default_factory=dict)

    @property
    def records(self) -> tuple[MetricResult, ...]:
        return tuple(row for output in self.outputs.values() for row in output.records)
