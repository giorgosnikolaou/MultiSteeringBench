"""Joint-affordance coverage constraints and adaptive selection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from multisteer.data.affordance.annotation.schemas import AnnotatedCandidate


@dataclass(frozen=True)
class CoverageConstraint:
    affordance_ids: tuple[str, ...]
    minimum_probability: float
    required_count: int


@dataclass(frozen=True)
class CoverageSelection:
    selected: tuple[AnnotatedCandidate, ...]
    surplus: tuple[AnnotatedCandidate, ...]
    counts: dict[tuple[str, ...], int]
    deficits: dict[tuple[str, ...], int]
    size_deficit: int

    @property
    def complete(self) -> bool:
        return self.size_deficit == 0 and not any(self.deficits.values())


def compile_constraints(
    config: Mapping[str, Any],
    *,
    affordance_ids: Sequence[str],
    dataset_size: int,
) -> tuple[CoverageConstraint, ...]:
    """Expand probabilities by tuple order and apply exclusions and overrides."""

    order = {affordance_id: index for index, affordance_id in enumerate(affordance_ids)}

    def canonical(items: Sequence[str]) -> tuple[str, ...]:
        if len(items) != len(set(items)) or not set(items) <= set(order):
            raise ValueError(f"invalid affordance tuple: {list(items)}")
        return tuple(sorted(items, key=order.__getitem__))

    probabilities = config["minimum_probabilities"]
    base_affordances = tuple(probabilities.get("base_affordances", affordance_ids))
    if not base_affordances or len(base_affordances) != len(set(base_affordances)):
        raise ValueError("coverage base_affordances must be nonempty and unique")
    if unknown := set(base_affordances) - set(affordance_ids):
        raise ValueError(f"unknown coverage base affordances: {sorted(unknown)}")
    excluded = {canonical(items) for items in probabilities.get("excluded_tuples", [])}
    overrides = {
        canonical(item["affordances"]): float(item["minimum_probability"])
        for item in probabilities.get("overrides", [])
    }
    compiled: dict[tuple[str, ...], float] = {}
    for raw_order, raw_probability in probabilities["by_order"].items():
        tuple_order = int(raw_order)
        probability = float(raw_probability)
        if not 2 <= tuple_order <= len(base_affordances):
            raise ValueError(f"invalid coverage tuple order: {tuple_order}")
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"invalid minimum probability: {probability}")
        for items in combinations(base_affordances, tuple_order):
            if items not in excluded:
                compiled[items] = probability
    for items, probability in overrides.items():
        if items not in compiled:
            raise ValueError(f"coverage override has no matching constraint: {list(items)}")
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"invalid minimum probability: {probability}")
        compiled[items] = probability
    for item in probabilities.get("additional", []):
        items = canonical(item["affordances"])
        if len(items) < 2:
            raise ValueError(f"invalid additional coverage tuple: {list(items)}")
        probability = float(item["minimum_probability"])
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"invalid minimum probability: {probability}")
        compiled[items] = probability
    return tuple(
        CoverageConstraint(items, probability, math.ceil(dataset_size * probability))
        for items, probability in compiled.items()
        if probability > 0.0
    )


def select_candidates(
    candidates: Sequence[AnnotatedCandidate],
    *,
    dataset_size: int,
    constraints: Sequence[CoverageConstraint],
) -> CoverageSelection:
    """Select the best exact-size subset, allowing measured coverage deficits."""

    unique_by_hash: dict[str, AnnotatedCandidate] = {}
    for item in candidates:
        unique_by_hash.setdefault(item.candidate.content_hash, item)
    unique = list(unique_by_hash.values())
    if len(unique) <= dataset_size:
        return _selection(unique, [], dataset_size, constraints)

    candidate_count = len(unique)
    constraint_count = len(constraints)
    if not constraints:
        return _selection(unique[:dataset_size], unique[dataset_size:], dataset_size, constraints)

    matrix = lil_matrix((constraint_count + 1, candidate_count + constraint_count))
    matrix[0, :candidate_count] = 1.0
    labels = [set(item.affordances) for item in unique]
    for row, constraint in enumerate(constraints, start=1):
        target = set(constraint.affordance_ids)
        for column, candidate_labels in enumerate(labels):
            if target <= candidate_labels:
                matrix[row, column] = 1.0
        matrix[row, candidate_count + row - 1] = 1.0

    lower = np.array([dataset_size, *(item.required_count for item in constraints)], dtype=float)
    upper = np.array([dataset_size, *([np.inf] * constraint_count)], dtype=float)
    objective = np.zeros(candidate_count + constraint_count)
    objective[:candidate_count] = (
        np.arange(1, candidate_count + 1) * 1e-9 / candidate_count**2
    )
    objective[candidate_count:] = [1.0 / item.required_count for item in constraints]
    bounds = Bounds(
        np.zeros(candidate_count + constraint_count),
        np.array([*([1.0] * candidate_count), *(item.required_count for item in constraints)]),
    )
    result = milp(
        objective,
        integrality=np.array([*([1] * candidate_count), *([0] * constraint_count)]),
        bounds=bounds,
        constraints=LinearConstraint(matrix.tocsr(), lower, upper),
    )
    if result.x is None:
        raise RuntimeError("coverage selection failed")
    selected_indices = {
        index for index, value in enumerate(result.x[:candidate_count]) if value > 0.5
    }
    selected = [item for index, item in enumerate(unique) if index in selected_indices]
    surplus = [item for index, item in enumerate(unique) if index not in selected_indices]
    return _selection(selected, surplus, dataset_size, constraints)


def schedule_targets(
    constraints: Sequence[CoverageConstraint],
    deficits: Mapping[tuple[str, ...], int],
    *,
    count: int,
    affordance_ids: Sequence[str],
    start_index: int,
) -> list[tuple[str, ...]]:
    """Prioritize targets that cover the most outstanding tuple deficits."""

    outstanding = {key: value for key, value in deficits.items() if value > 0}
    if not outstanding:
        return [
            (affordance_ids[(start_index + offset) % len(affordance_ids)],)
            for offset in range(count)
        ]

    constraint_by_tuple = {item.affordance_ids: item for item in constraints}
    possible_targets = [
        item.affordance_ids
        for item in constraints
        if any(set(deficit) <= set(item.affordance_ids) for deficit in outstanding)
    ]
    remaining = dict(outstanding)
    targets: list[tuple[str, ...]] = []
    for _ in range(count):
        if not any(remaining.values()):
            remaining = dict(outstanding)
        target = max(
            possible_targets,
            key=lambda items: (
                sum(
                    remaining[covered] / constraint_by_tuple[covered].required_count
                    for covered in remaining
                    if set(covered) <= set(items)
                ),
                len(items),
                tuple(-affordance_ids.index(item) for item in items),
            ),
        )
        targets.append(target)
        for covered in remaining:
            if set(covered) <= set(target):
                remaining[covered] = max(0, remaining[covered] - 1)
    return targets


def coverage_report(
    selection: CoverageSelection,
    constraints: Sequence[CoverageConstraint],
    *,
    dataset_size: int,
    pool_size: int,
) -> dict[str, Any]:
    """Return a serializable summary of final or provisional coverage."""

    rows = []
    for constraint in constraints:
        count = selection.counts[constraint.affordance_ids]
        deficit = selection.deficits[constraint.affordance_ids]
        rows.append(
            {
                "affordances": list(constraint.affordance_ids),
                "order": len(constraint.affordance_ids),
                "minimum_probability": constraint.minimum_probability,
                "required_count": constraint.required_count,
                "selected_count": count,
                "selected_probability": round(count / dataset_size, 6),
                "deficit": deficit,
            }
        )
    orders = sorted({row["order"] for row in rows})
    return {
        "complete": selection.complete,
        "dataset_size": dataset_size,
        "pool_size": pool_size,
        "selected_size": len(selection.selected),
        "size_deficit": selection.size_deficit,
        "constraints_satisfied": sum(row["deficit"] == 0 for row in rows),
        "constraints_total": len(rows),
        "by_order": {
            str(order): {
                "satisfied": sum(row["deficit"] == 0 for row in rows if row["order"] == order),
                "total": sum(row["order"] == order for row in rows),
            }
            for order in orders
        },
        "constraints": rows,
    }


def render_coverage_report(report: Mapping[str, Any]) -> str:
    """Render a compact human-readable coverage report."""

    lines = [
        "COVERAGE REPORT",
        "=" * 80,
        f"Complete: {report['complete']}",
        f"Selected: {report['selected_size']}/{report['dataset_size']}",
        f"Candidate pool: {report['pool_size']}",
        f"Constraints: {report['constraints_satisfied']}/{report['constraints_total']} satisfied",
        *[
            f"Order {order}: {entry['satisfied']}/{entry['total']} satisfied"
            for order, entry in report["by_order"].items()
        ],
        "",
    ]
    for row in report["constraints"]:
        target = " + ".join(row["affordances"])
        lines.append(
            f"{target}: {row['selected_count']}/{row['required_count']} "
            f"({100 * row['selected_probability']:.1f}%), deficit={row['deficit']}"
        )
    return "\n".join(lines) + "\n"


def _selection(
    selected: Sequence[AnnotatedCandidate],
    surplus: Sequence[AnnotatedCandidate],
    dataset_size: int,
    constraints: Sequence[CoverageConstraint],
) -> CoverageSelection:
    labels = [set(item.affordances) for item in selected]
    counts = {
        constraint.affordance_ids: sum(set(constraint.affordance_ids) <= item for item in labels)
        for constraint in constraints
    }
    deficits = {
        constraint.affordance_ids: max(
            0, constraint.required_count - counts[constraint.affordance_ids]
        )
        for constraint in constraints
    }
    return CoverageSelection(
        selected=tuple(selected),
        surplus=tuple(surplus),
        counts=counts,
        deficits=deficits,
        size_deficit=max(0, dataset_size - len(selected)),
    )


__all__ = [
    "CoverageConstraint",
    "CoverageSelection",
    "compile_constraints",
    "coverage_report",
    "render_coverage_report",
    "schedule_targets",
    "select_candidates",
]
