"""Cheap calibration-time utility constraints."""

from pydantic import Field

from multisteer.calibration.objective import MetricInput, resolve_metric_input
from multisteer.core import FrozenModel, Identifier
from multisteer.evaluation.models import EvaluationInput, EvaluationReport


class AtwuFeasibilityConfig(FrozenModel):
    metric: Identifier = "repetitiveness"
    minimum_ratio: float = Field(default=0.85, gt=0.0)
    prompted_reference_attributes: tuple[Identifier, ...] = (
        "word_count_lt_50",
        "concise",
    )
    prompted_condition_id: Identifier = "positive_instruction_reference"
    instruction_seed: int = 8


class FeasibilityConfig(FrozenModel):
    atwu: AtwuFeasibilityConfig = Field(default_factory=AtwuFeasibilityConfig)
    # ATWU is deterministic. Rejecting locally infeasible generations before the
    # attribute suite prevents them from consuming LLM-judge requests.
    skip_infeasible_judging: bool = True


class AtwuFeasibilityResult(FrozenModel):
    metric: Identifier
    candidate_condition_id: Identifier
    reference_condition_id: Identifier
    candidate_mean: float = Field(allow_inf_nan=False)
    reference_mean: float = Field(allow_inf_nan=False)
    minimum_ratio: float
    minimum_mean: float = Field(allow_inf_nan=False)
    ratio: float = Field(allow_inf_nan=False)
    violation: float = Field(allow_inf_nan=False)
    feasible: bool


def uses_prompted_reference(
    attributes: set[str] | frozenset[str], config: AtwuFeasibilityConfig
) -> bool:
    return bool(attributes & set(config.prompted_reference_attributes))


def evaluate_atwu_feasibility(
    report: EvaluationReport,
    data: EvaluationInput,
    config: AtwuFeasibilityConfig,
    *,
    candidate_condition_id: str,
    reference_condition_id: str,
) -> AtwuFeasibilityResult:
    """Require mean candidate ATWU to reach a fixed fraction of its reference."""
    candidate = resolve_metric_input(
        "atwu_candidate",
        MetricInput(metric=config.metric, condition_id=candidate_condition_id),
        candidate_condition_id,
        report,
        data,
    )
    reference = resolve_metric_input(
        "atwu_reference",
        MetricInput(metric=config.metric, condition_id=reference_condition_id),
        reference_condition_id,
        report,
        data,
    )
    minimum = config.minimum_ratio * reference
    violation = minimum - candidate
    ratio = candidate / reference if reference > 0 else (1.0 if candidate >= minimum else 0.0)
    return AtwuFeasibilityResult(
        metric=config.metric,
        candidate_condition_id=candidate_condition_id,
        reference_condition_id=reference_condition_id,
        candidate_mean=candidate,
        reference_mean=reference,
        minimum_ratio=config.minimum_ratio,
        minimum_mean=minimum,
        ratio=ratio,
        violation=violation,
        feasible=violation <= 0,
    )


def normalized_violation(result: AtwuFeasibilityResult) -> float:
    """Expose a finite positive constraint value without changing pass/fail semantics."""
    return result.violation / max(abs(result.minimum_mean), 1.0)
