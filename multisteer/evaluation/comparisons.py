"""Compare saved attribute scores and compute joint success without new scoring."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import TypedDict

from multisteer.evaluation.aggregate import Estimate, estimate, index_results
from multisteer.evaluation.models import Condition, MetricResult, MetricScore, MetricStatus


class ConditionComparison(TypedDict):
    success_rate: Estimate
    success_delta: Estimate
    score: Estimate


class AttributeComparison(TypedDict):
    metric: str | None
    attribute_id: str
    reference_condition: str
    n_shared: int
    n_eligible: int
    n_valid: int
    conditions: dict[str, ConditionComparison]


def compare_attribute(
    results: Sequence[MetricResult],
    attribute_id: str,
    condition_ids: Sequence[str],
    *,
    metric_id: str | None = None,
    bootstrap_samples: int = 2000,
    seed: int = 8,
) -> AttributeComparison:
    """Use the same valid prompt/sample pairs for every condition; the first is the reference."""
    if len(condition_ids) < 2 or len(set(condition_ids)) != len(condition_ids):
        raise ValueError("provide at least two unique condition IDs")
    candidates = {row.metric for row in results if row.attribute_id == attribute_id}
    if metric_id is None:
        if len(candidates) > 1:
            raise ValueError("multiple metric instances score this attribute; specify metric_id")
        metric_id = next(iter(candidates), None)

    rows_by_condition: dict[str, list[MetricResult]] = {
        condition: [] for condition in condition_ids
    }
    for row in results:
        if (
            row.metric == metric_id
            and row.attribute_id == attribute_id
            and row.condition_id in rows_by_condition
        ):
            rows_by_condition[row.condition_id].append(row)
    panels = {condition: index_results(rows) for condition, rows in rows_by_condition.items()}
    shared = set.intersection(*(set(panel) for panel in panels.values()))
    eligible = {
        key for key in shared if all(p[key].status != "ineligible" for p in panels.values())
    }
    valid = sorted(key for key in eligible if all(p[key].status == "ok" for p in panels.values()))
    reference = panels[condition_ids[0]]

    comparisons: dict[str, ConditionComparison] = {}
    for condition, panel in panels.items():
        rows = [panel[key] for key in valid]
        comparisons[condition] = ConditionComparison(
            success_rate=estimate(rows, field="success", samples=bootstrap_samples, seed=seed),
            success_delta=estimate(
                rows, field="success", reference=reference, samples=bootstrap_samples, seed=seed
            ),
            score=estimate(rows, samples=bootstrap_samples, seed=seed),
        )
    return AttributeComparison(
        metric=metric_id,
        attribute_id=attribute_id,
        reference_condition=condition_ids[0],
        n_shared=len(shared),
        n_eligible=len(eligible),
        n_valid=len(valid),
        conditions=comparisons,
    )


def _joint_score(rows: Mapping[str, MetricResult], targets: Sequence[str]) -> MetricScore:
    selected: list[MetricResult] = []
    for attribute in targets:
        row = rows.get(attribute)
        if row is None:
            return MetricScore(status="insufficient", details={"reason": "unscored targets"})
        selected.append(row)

    # Preserve eligibility and failures before applying the all-success rule.
    statuses: tuple[MetricStatus, ...] = ("ineligible", "error", "insufficient")
    for status in statuses:
        if any(row.status == status for row in selected):
            return MetricScore(status=status)
    if any(row.success is None for row in selected):
        return MetricScore(status="insufficient", details={"reason": "missing success flag"})
    passed = all(row.success for row in selected)
    return MetricScore(value=float(passed), success=passed)


def joint_success(
    results: Sequence[MetricResult],
    conditions: Sequence[Condition],
    metrics: Mapping[str, str],
    *,
    name: str = "joint_success",
) -> tuple[MetricResult, ...]:
    """Map each target attribute to one metric, then require all targets to succeed."""
    observations: dict[tuple[str, str, int], dict[str, MetricResult]] = defaultdict(dict)
    selected_metrics = set(metrics.values())
    for row in results:
        key = row.condition_id, row.prompt_id, row.sample_id
        if row.axis == 2:
            observations.setdefault(key, {})
        if row.metric not in selected_metrics:
            continue
        if row.axis != 2 or row.attribute_id is None or metrics.get(row.attribute_id) != row.metric:
            raise ValueError(f"{row.metric}: must score the mapped attribute on axis 2")
        if row.attribute_id in observations[key]:
            raise ValueError(f"duplicate attribute score: {key}, {row.attribute_id}")
        observations[key][row.attribute_id] = row

    targets = {condition.id: condition.targeted_attributes for condition in conditions}
    output: list[MetricResult] = []
    for (condition, prompt, sample), rows in sorted(observations.items()):
        if not targets[condition]:
            continue
        score = _joint_score(rows, targets[condition])
        output.append(
            MetricResult(
                prompt_id=prompt,
                sample_id=sample,
                condition_id=condition,
                axis=2,
                metric=name,
                handler="joint_success",
                status=score.status,
                value=score.value,
                success=score.success,
                details=score.details,
            )
        )
    return tuple(output)
