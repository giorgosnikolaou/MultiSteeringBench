"""Summaries describing how the annotation pipeline is labeling prompts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from multisteer.data.affordance.annotation.schemas import AnnotatedCandidate, RejectedAnnotation
from multisteer.data.affordance.generation.schemas import GenerationRequest


def compute_annotation_statistics(
    *,
    requests: Sequence[GenerationRequest],
    annotated: Sequence[AnnotatedCandidate],
    annotation_rejected: Sequence[RejectedAnnotation],
    affordance_ids: Sequence[str],
) -> dict[str, Any]:
    """Aggregate affordance label distributions, target recall, and rejection reasons."""

    requests_by_id = {request.request_id: request for request in requests}
    affordance_ids = list(affordance_ids)
    annotated_count = len(annotated)
    rejected_count = len(annotation_rejected)
    decided_count = annotated_count + rejected_count

    label_counts = Counter(
        affordance_id for candidate in annotated for affordance_id in candidate.affordances
    )
    labels_per_prompt = [len(candidate.affordances) for candidate in annotated]
    label_histogram = Counter(labels_per_prompt)

    targeted: Counter[str] = Counter()
    targeted_and_labeled: Counter[str] = Counter()
    for candidate in annotated:
        target = requests_by_id[candidate.candidate.request_id].target_affordance_ids
        key = " + ".join(target)
        targeted[key] += 1
        if set(target) <= set(candidate.affordances):
            targeted_and_labeled[key] += 1

    decisions: dict[str, Counter[str]] = {
        affordance_id: Counter() for affordance_id in affordance_ids
    }
    for candidate in annotated:
        for affordance_id in affordance_ids:
            decision = "yes" if affordance_id in candidate.affordances else "no"
            decisions[affordance_id][decision] += 1
    for rejection in annotation_rejected:
        for output in rejection.annotator_outputs:
            if output is None:
                continue
            for affordance_id in affordance_ids:
                decision = output.affordances.get(affordance_id)
                if decision is not None:
                    decisions[affordance_id][decision] += 1

    rejection_codes = Counter(
        code for rejection in annotation_rejected for code in rejection.failure_codes
    )
    rejected_by_target = Counter(
        " + ".join(requests_by_id[rejection.candidate.request_id].target_affordance_ids)
        for rejection in annotation_rejected
    )

    return {
        "totals": {
            "annotated": annotated_count,
            "rejected": rejected_count,
            "decided": decided_count,
            "acceptance_rate_percent": _percent(annotated_count, decided_count),
        },
        "affordance_labels": {
            affordance_id: {
                "count": label_counts[affordance_id],
                "percent_of_annotated": _percent(label_counts[affordance_id], annotated_count),
            }
            for affordance_id in affordance_ids
        },
        "target_tuple_recall": {
            target: {
                "targeted": targeted[target],
                "labeled_with_target": targeted_and_labeled[target],
                "percent": _percent(targeted_and_labeled[target], targeted[target]),
            }
            for target in sorted(targeted)
        },
        "labels_per_prompt": {
            "mean": round(sum(labels_per_prompt) / annotated_count, 2) if annotated_count else 0.0,
            "min": min(labels_per_prompt, default=0),
            "max": max(labels_per_prompt, default=0),
            "unlabeled": label_histogram[0],
            "histogram": {
                str(count): {
                    "count": label_histogram[count],
                    "percent_of_annotated": _percent(label_histogram[count], annotated_count),
                }
                for count in sorted(label_histogram)
            },
        },
        "affordance_decisions": {
            affordance_id: {
                decision: decisions[affordance_id][decision] for decision in ("yes", "no")
            }
            for affordance_id in affordance_ids
        },
        "rejections": {
            "by_failure_code": {
                code: {
                    "count": rejection_codes[code],
                    "percent_of_rejected": _percent(rejection_codes[code], rejected_count),
                }
                for code in sorted(rejection_codes)
            },
            "by_target_tuple": dict(sorted(rejected_by_target.items())),
        },
    }


def render_annotation_statistics(statistics: Mapping[str, Any]) -> str:
    """Render computed statistics as an aligned, human-readable text report."""

    totals = statistics["totals"]
    lines: list[str] = ["ANNOTATION STATISTICS", "=" * 60, ""]
    lines += _section(
        "Totals",
        [
            ("annotated prompts", str(totals["annotated"])),
            ("rejected by annotation", str(totals["rejected"])),
            ("acceptance rate", f"{totals['acceptance_rate_percent']:.1f}%"),
        ],
    )
    lines += _section(
        "Affordance labels (share of annotated prompts)",
        [
            (affordance_id, f"{entry['count']:>5}  {entry['percent_of_annotated']:>6.1f}%")
            for affordance_id, entry in statistics["affordance_labels"].items()
        ],
    )
    lines += _section(
        "Target tuple recall (annotated prompts labeled with every target)",
        [
            (
                affordance_id,
                f"{entry['labeled_with_target']:>3}/{entry['targeted']:<3}  "
                f"{entry['percent']:>6.1f}%",
            )
            for affordance_id, entry in statistics["target_tuple_recall"].items()
        ],
    )
    per_prompt = statistics["labels_per_prompt"]
    lines += _section(
        "Labels per prompt",
        [
            ("mean", f"{per_prompt['mean']:.2f}"),
            ("min / max", f"{per_prompt['min']} / {per_prompt['max']}"),
            ("prompts with no label", str(per_prompt["unlabeled"])),
            *[
                (
                    f"{count} label(s)",
                    f"{entry['count']:>5}  {entry['percent_of_annotated']:>6.1f}%",
                )
                for count, entry in per_prompt["histogram"].items()
            ],
        ],
    )
    lines += _section(
        "Annotator decisions per affordance (all complete annotator outputs)",
        [
            (
                affordance_id,
                f"yes {entry['yes']:>4}   no {entry['no']:>4}",
            )
            for affordance_id, entry in statistics["affordance_decisions"].items()
        ],
    )
    rejections = statistics["rejections"]
    lines += _section(
        "Rejections by failure code (share of rejected prompts)",
        [
            (code, f"{entry['count']:>5}  {entry['percent_of_rejected']:>6.1f}%")
            for code, entry in rejections["by_failure_code"].items()
        ]
        or [("(none)", "")],
    )
    lines += _section(
        "Rejections by target tuple",
        [
            (affordance_id, str(count))
            for affordance_id, count in rejections["by_target_tuple"].items()
        ]
        or [("(none)", "")],
    )
    return "\n".join(lines).rstrip() + "\n"


def _section(title: str, rows: Iterable[tuple[str, str]]) -> list[str]:
    rows = list(rows)
    width = max((len(label) for label, _ in rows), default=0)
    lines = [title, "-" * len(title)]
    for label, value in rows:
        lines.append(f"  {label:<{width}}  {value}".rstrip())
    lines.append("")
    return lines


def _percent(part: int, whole: int) -> float:
    return round(100.0 * part / whole, 1) if whole else 0.0


__all__ = ["compute_annotation_statistics", "render_annotation_statistics"]
