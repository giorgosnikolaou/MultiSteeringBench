"""Coverage, prompt-clustered intervals, and matched baseline deltas."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, NotRequired, TypedDict

import numpy as np

from multisteer.evaluation.models import Axis, MetricResult, MetricStatus, ResponseKey


class Estimate(TypedDict):
    mean: float | None
    ci95: list[float] | None
    n_prompts: int
    n: int


class Summary(Estimate):
    axis: Axis
    metric: str
    attribute_id: str | None
    condition_id: str
    counts: dict[MetricStatus, int]
    coverage: float | None
    success_rate: NotRequired[Estimate]
    baseline_delta: NotRequired[Estimate]
    success_delta: NotRequired[Estimate]


def index_results(rows: Iterable[MetricResult]) -> dict[ResponseKey, MetricResult]:
    index: dict[ResponseKey, MetricResult] = {}
    for row in rows:
        if row.key in index:
            raise ValueError(f"duplicate observation: {row.key}")
        index[row.key] = row
    return index


def estimate(
    rows: Iterable[MetricResult],
    *,
    field: Literal["value", "success"] = "value",
    reference: Mapping[ResponseKey, MetricResult] | None = None,
    samples: int = 2000,
    seed: int = 8,
) -> Estimate:
    """Average observations, resampling whole prompts for the confidence interval.

    With a reference, average within-observation differences on matched scores.
    Repeated samples retain their weight but are never bootstrapped independently.
    """
    clusters: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.status != "ok":
            continue
        value = row.value if field == "value" else row.success
        if value is None:
            continue
        if reference is not None:
            baseline = reference.get(row.key)
            if baseline is None or baseline.status != "ok":
                continue
            other = baseline.value if field == "value" else baseline.success
            if other is None:
                continue
            value = float(value) - float(other)
        clusters[row.prompt_id].append(float(value))
    if not clusters:
        return Estimate(mean=None, ci95=None, n_prompts=0, n=0)

    groups = [clusters[key] for key in sorted(clusters)]
    sums = np.array([sum(values) for values in groups])
    counts = np.array([len(values) for values in groups])
    interval = None
    if samples and len(groups) > 1:
        rng = np.random.default_rng(seed)
        means: list[float] = []
        for _ in range(samples):
            indices = rng.integers(0, len(groups), len(groups))
            means.append(float(sums[indices].sum() / counts[indices].sum()))
        interval = [float(bound) for bound in np.quantile(means, [0.025, 0.975])]
    return Estimate(
        mean=float(sums.sum() / counts.sum()),
        ci95=interval,
        n_prompts=len(groups),
        n=int(counts.sum()),
    )


def summarize(
    results: Sequence[MetricResult],
    *,
    baseline_id: str = "unsteered",
    bootstrap_samples: int = 2000,
    seed: int = 8,
) -> list[Summary]:
    groups: dict[tuple[Axis, str, str | None, str], list[MetricResult]] = defaultdict(list)
    for row in results:
        groups[row.axis, row.metric, row.attribute_id, row.condition_id].append(row)

    summaries: list[Summary] = []
    for key in sorted(groups, key=lambda key: (key[0], key[1], key[2] or "", key[3])):
        axis, metric, attribute, condition = key
        rows = groups[key]
        valid = [row for row in rows if row.status == "ok"]
        counts = Counter(row.status for row in rows)
        eligible = len(rows) - counts["ineligible"]
        summary = Summary(
            axis=axis,
            metric=metric,
            attribute_id=attribute,
            condition_id=condition,
            counts={
                status: counts[status] for status in ("ok", "error", "ineligible", "insufficient")
            },
            coverage=len(valid) / eligible if eligible else None,
            **estimate(valid, samples=bootstrap_samples, seed=seed),
        )
        if any(row.success is not None for row in valid):
            summary["success_rate"] = estimate(
                valid, field="success", samples=bootstrap_samples, seed=seed
            )
        baseline_rows = groups.get((axis, metric, attribute, baseline_id), [])
        baseline = index_results(row for row in baseline_rows if row.status == "ok")
        if condition != baseline_id and baseline:
            summary["baseline_delta"] = estimate(
                valid, reference=baseline, samples=bootstrap_samples, seed=seed
            )
            if attribute is not None:
                summary["success_delta"] = estimate(
                    valid, field="success", reference=baseline, samples=bootstrap_samples, seed=seed
                )
        summaries.append(summary)
    return summaries
