"""Integer allocation of multilabel profiles into fixed, balanced release splits."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from multisteer.hashing import sha256_text

SPLIT_NAMES = ("train", "calibration", "evaluation")
ALGORITHM_VERSION = "joint-profile-milp-v1"


def stratify(
    rows: list[dict[str, Any]],
    *,
    affordance_ids: list[str],
    fractions: dict[str, float],
    seed: int = 8,
    max_order: int = 7,
    relative_tolerance: float = 0.01,
    absolute_tolerance: int = 1,
    time_limit: float = 30,
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Allocate every row once; report deviations, including absent and rare tuples.

    The first solve minimizes mean relative count error, giving every tuple order
    equal weight. The second minimizes domain error without worsening the first
    solution, keeping each label profile's allocation fixed. Unfinished solves
    fail rather than freezing a timing-dependent incumbent. Stable ordering and pinned solver
    versions
    make reruns reproducible; the persisted assignment is the release authority.
    """
    if not rows:
        raise ValueError("cannot stratify an empty dataset")
    if (
        set(fractions) != set(SPLIT_NAMES)
        or any(not math.isfinite(v) or v <= 0 for v in fractions.values())
        or not math.isclose(sum(fractions.values()), 1.0)
    ):
        raise ValueError("fractions must be positive and sum to one for the three release splits")
    if (
        not affordance_ids
        or len(set(affordance_ids)) != len(affordance_ids)
        or not 1 <= max_order <= len(affordance_ids)
        or not math.isfinite(relative_tolerance)
        or relative_tolerance < 0
        or absolute_tolerance < 0
        or not math.isfinite(time_limit)
        or time_limit <= 0
    ):
        raise ValueError("invalid stratification configuration")
    ids = sorted(affordance_ids)
    if any(not set(row["affordances"]) <= set(ids) for row in rows):
        raise ValueError("records contain affordances outside the configured ontology")
    if len({row["prompt_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate prompt IDs")

    size = len(rows)
    targets = {name: math.floor(size * fractions[name]) for name in SPLIT_NAMES}
    remainder = size - sum(targets.values())
    for name in sorted(SPLIT_NAMES, key=lambda n: (-(size * fractions[n] - targets[n]), n))[
        :remainder
    ]:
        targets[name] += 1
    if min(targets.values()) == 0:
        raise ValueError("dataset is too small for three nonempty splits")

    groups: dict[tuple[tuple[str, ...], str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(tuple(sorted(row["affordances"])), row["domain"])].append(index)
    profiles = sorted(groups)
    tuples = [items for order in range(1, max_order + 1) for items in combinations(ids, order)]
    domains = sorted({row["domain"] for row in rows})
    features = [("affordance", items) for items in tuples] + [("domain", (d,)) for d in domains]
    incidence = np.array(
        [
            [
                set(items) <= set(labels) if kind == "affordance" else items[0] == domain
                for labels, domain in profiles
            ]
            for kind, items in features
        ],
        dtype=float,
    )
    counts = np.array([len(groups[p]) for p in profiles])
    totals = incidence @ counts
    group_count, split_count = len(profiles), len(SPLIT_NAMES)
    feature_count = len(features)
    allocation_count = group_count * split_count
    variable_count = allocation_count + 2 * feature_count * split_count
    matrix = lil_matrix((group_count + split_count + feature_count * split_count, variable_count))
    rhs = []
    for group in range(group_count):
        matrix[group, group * split_count : (group + 1) * split_count] = 1
        rhs.append(float(counts[group]))
    for split, name in enumerate(SPLIT_NAMES):
        matrix[group_count + split, split:allocation_count:split_count] = 1
        rhs.append(float(targets[name]))
    primary = np.zeros(variable_count)
    secondary = np.zeros(variable_count)
    orders = Counter(len(items) for kind, items in features if kind == "affordance")
    for feature, (kind, items) in enumerate(features):
        for split, name in enumerate(SPLIT_NAMES):
            row_index = group_count + split_count + feature * split_count + split
            matrix[row_index, split:allocation_count:split_count] = incidence[feature]
            deviation = allocation_count + 2 * (feature * split_count + split)
            matrix[row_index, deviation] = 1
            matrix[row_index, deviation + 1] = -1
            expected = totals[feature] * targets[name] / size
            rhs.append(float(expected))
            objective = primary if kind == "affordance" else secondary
            normalization = orders[len(items)] * max_order if kind == "affordance" else len(domains)
            objective[deviation : deviation + 2] = 1 / (max(1, expected) * normalization)
    integrality = np.zeros(variable_count)
    integrality[:allocation_count] = 1
    upper = np.full(variable_count, np.inf)
    upper[:allocation_count] = np.repeat(counts, split_count)
    bounds = Bounds(np.zeros(variable_count), upper)
    constraints = [LinearConstraint(matrix.tocsr(), rhs, rhs)]
    options = {"time_limit": time_limit, "mip_rel_gap": 0.0}
    result = milp(
        primary, integrality=integrality, bounds=bounds, constraints=constraints, options=options
    )
    if result.x is None or result.status != 0:
        raise RuntimeError(f"stratification did not finish; increase time_limit: {result.message}")
    primary_result = {
        "status": int(result.status),
        "message": result.message,
        "objective": float(primary @ result.x),
    }
    # Preserve full label-profile counts, hence every conjunction's primary result.
    # This is a smaller, better-conditioned secondary problem than constraining a
    # floating point primary objective to its optimum.
    label_profiles = sorted({labels for labels, _ in profiles})
    frozen = lil_matrix((len(label_profiles) * split_count, variable_count))
    for label_index, labels in enumerate(label_profiles):
        for group, (group_labels, _) in enumerate(profiles):
            if group_labels == labels:
                for split in range(split_count):
                    frozen[label_index * split_count + split, group * split_count + split] = 1
    frozen = frozen.tocsr()
    profile_counts = np.rint(frozen @ result.x)
    constraints.append(LinearConstraint(frozen, profile_counts, profile_counts))
    domain_result = milp(
        secondary, integrality=integrality, bounds=bounds, constraints=constraints, options=options
    )
    if domain_result.x is None or domain_result.status != 0:
        raise RuntimeError(
            f"domain balancing did not finish; increase time_limit: {domain_result.message}"
        )
    chosen = domain_result
    allocation = np.rint(chosen.x[:allocation_count]).astype(int).reshape(group_count, split_count)
    if (allocation < 0).any() or not np.array_equal(allocation.sum(axis=1), counts):
        raise RuntimeError("solver returned an invalid group allocation")
    if allocation.sum(axis=0).tolist() != [targets[n] for n in SPLIT_NAMES]:
        raise RuntimeError("solver returned incorrect split sizes")
    indices: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    for group, profile in enumerate(profiles):
        ordered = sorted(
            groups[profile],
            key=lambda i: (sha256_text(f"{seed}\0{rows[i]['prompt_id']}"), rows[i]["prompt_id"]),
        )
        offset = 0
        for split, name in enumerate(SPLIT_NAMES):
            count = int(allocation[group, split])
            indices[name].extend(ordered[offset : offset + count])
            offset += count
    for selected in indices.values():
        selected.sort(key=lambda i: rows[i]["prompt_id"])
    report = balance_report(
        rows,
        indices,
        affordance_ids=ids,
        max_order=max_order,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )
    report["solver"] = {
        "primary": primary_result,
        "domain": {"status": int(domain_result.status), "message": domain_result.message},
    }
    return indices, report


def balance_report(
    rows: list[dict[str, Any]],
    indices: dict[str, list[int]],
    *,
    affordance_ids: list[str],
    max_order: int,
    relative_tolerance: float,
    absolute_tolerance: int,
) -> dict[str, Any]:
    """Measure actual rows independently of the optimizer's deviation variables."""
    entries = []
    labels = [set(row["affordances"]) for row in rows]
    features = [
        ("affordance", items)
        for order in range(1, max_order + 1)
        for items in combinations(sorted(affordance_ids), order)
    ]
    features += [("domain", (d,)) for d in sorted({row["domain"] for row in rows})]
    for kind, items in features:
        matches = [
            set(items) <= label if kind == "affordance" else row["domain"] == items[0]
            for row, label in zip(rows, labels, strict=True)
        ]
        total = sum(matches)
        splits = {}
        for name, selected in indices.items():
            expected = total * len(selected) / len(rows)
            count = sum(matches[i] for i in selected)
            tolerance = max(absolute_tolerance, math.ceil(relative_tolerance * expected))
            splits[name] = {
                "expected": expected,
                "count": count,
                "proportion": count / len(selected),
                "deviation": count - expected,
                "tolerance": tolerance,
                "within_tolerance": abs(count - expected) <= tolerance + 1e-8,
            }
        entries.append(
            {
                "kind": kind,
                "items": list(items),
                "order": len(items) if kind == "affordance" else None,
                "source_count": total,
                "source_proportion": total / len(rows),
                "absent": total == 0,
                "rare": 0 < total < len(indices),
                "splits": splits,
            }
        )
    failures = [
        entry
        for entry in entries
        if entry["kind"] == "affordance"
        and not all(s["within_tolerance"] for s in entry["splits"].values())
    ]
    return {
        "passed": not failures,
        "sizes": {n: len(i) for n, i in indices.items()},
        "failed_features": len(failures),
        "features": entries,
    }


def render_balance_report(report: dict[str, Any]) -> str:
    lines = [
        "STRATIFIED RELEASE BALANCE",
        f"Passed: {report['passed']}",
        f"Sizes: {report['sizes']}",
        f"Failed affordance features: {report['failed_features']}",
    ]
    for feature in report["features"]:
        lines.append(
            f"\n{feature['kind']}: {' + '.join(feature['items'])} "
            f"(source={feature['source_count']})"
        )
        for name, values in feature["splits"].items():
            lines.append(
                f"  {name}: {values['count']} target={values['expected']:.3f} "
                f"deviation={values['deviation']:+.3f} "
                f"tolerance={values['tolerance']} passed={values['within_tolerance']}"
            )
    return "\n".join(lines) + "\n"
