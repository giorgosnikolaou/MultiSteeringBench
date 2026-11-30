"""Select metric summaries, check their coverage, and pass scalars to a criterion."""

import math
from typing import Any, Literal

from pydantic import Field

from multisteer.calibration.criteria import Criterion, CriterionConfig, CriterionResult
from multisteer.core import FrozenModel, Identifier
from multisteer.evaluation.models import EvaluationInput, EvaluationReport


class ObjectiveError(ValueError):
    """An unusable evaluation result that the coordinator may retry."""


class MetricInput(FrozenModel):
    metric: Identifier
    field: Identifier = "mean"
    condition_id: Identifier | None = None
    where: dict[str, Any] = Field(default_factory=dict)


class ObjectiveConfig(FrozenModel):
    direction: Literal["maximize", "minimize"] = "maximize"
    condition_id: Identifier = "steered"
    inputs: dict[Identifier, MetricInput]
    criterion: CriterionConfig


class ObjectiveResult(FrozenModel):
    inputs: dict[str, float]
    criterion: CriterionResult


def is_complete(
    report: EvaluationReport,
    entry: MetricInput,
    condition: str,
    data: EvaluationInput | None = None,
) -> bool:
    """Whether all applicable observations have the scores needed for this field."""
    records = report.outputs[entry.metric].records
    rows = [
        r
        for r in records
        if r.condition_id == condition
        and all(getattr(r, key, r.details.get(key)) == value for key, value in entry.where.items())
    ]
    if data is not None and not entry.where:
        generated = {r.key for r in data.responses if r.condition_id == condition}
        # A strict subset of the response panel means some records were omitted.
        if {r.key for r in rows} < generated:
            return False
    required = [r for r in rows if r.status != "ineligible"]
    if entry.field.startswith(("baseline_delta.", "success_delta.")):
        baselines = {
            r.key: r for r in records if r.condition_id == report.resolved_config.baseline_id
        }
        required = [*required, *(baselines.get(r.key) for r in required)]
    needs_success = entry.field.startswith(("success_rate.", "success_delta."))
    return bool(required) and all(
        r is not None and r.status == "ok" and (not needs_success or r.success is not None)
        for r in required
    )


def resolve_input(
    name: str,
    report: EvaluationReport,
    config: ObjectiveConfig,
    data: EvaluationInput | None = None,
) -> float:
    """Select one finite metric value and require complete coverage."""
    entry = config.inputs[name]
    return resolve_metric_input(name, entry, config.condition_id, report, data)


def resolve_metric_input(
    name: str,
    entry: MetricInput,
    default_condition: str,
    report: EvaluationReport,
    data: EvaluationInput | None = None,
) -> float:
    """Resolve one selector outside or inside the configured scalar objective."""
    condition = entry.condition_id or default_condition
    rows = [
        row
        for row in report.summary
        if row.get("metric") == entry.metric
        and row.get("condition_id") == condition
        and all(row.get(key) == value for key, value in entry.where.items())
    ]
    if len(rows) != 1:
        raise ObjectiveError(f"{name}: selector matched {len(rows)} summary rows, expected one")
    # Check completeness first: when every judge request failed, the summary row has no
    # success rate at all, and that must stay a retryable failure rather than a KeyError.
    if not is_complete(report, entry, condition, data):
        raise ObjectiveError(f"{name}: incomplete metric results")
    value: Any = rows[0]
    for key in entry.field.split("."):
        value = value[key]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ObjectiveError(f"{name}: summary value must be finite")
    return float(value)


def evaluate_objective(
    report: EvaluationReport,
    config: ObjectiveConfig,
    scorer: Criterion,
    data: EvaluationInput | None = None,
) -> ObjectiveResult:
    """Resolve inputs for the prepared criterion and return its result."""
    inputs = {name: resolve_input(name, report, config, data) for name in sorted(scorer.inputs)}
    return ObjectiveResult(inputs=inputs, criterion=scorer(inputs))
