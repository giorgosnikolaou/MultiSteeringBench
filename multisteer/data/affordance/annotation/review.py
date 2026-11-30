"""Human-readable views of accepted and rejected prompt annotations."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from multisteer.data.affordance.annotation.schemas import (
    AnnotatedCandidate,
    Annotation,
    RejectedAnnotation,
)
from multisteer.data.affordance.core.artifacts import read_jsonl, write_text
from multisteer.data.affordance.generation.schemas import GenerationRequest

_RULE_WIDTH = 100
_RULE = "=" * _RULE_WIDTH


def render_accepted_review(
    annotated: Sequence[AnnotatedCandidate],
    *,
    affordance_ids: Sequence[str],
) -> str:
    """Render accepted prompts with only their prompt, domain, and positive affordances."""

    ordered_affordance_ids = tuple(affordance_ids)
    blocks: list[str] = []
    for item in annotated:
        unknown = set(item.affordances) - set(ordered_affordance_ids)
        if unknown:
            raise ValueError(
                f"accepted candidate {item.candidate.candidate_id} has unknown affordances: "
                f"{sorted(unknown)}"
            )
        positive = [
            affordance_id
            for affordance_id in ordered_affordance_ids
            if affordance_id in item.affordances
        ]
        affordances = "\n".join(f"- {affordance_id}" for affordance_id in positive) or "(none)"
        blocks.append(
            "\n".join(
                [
                    _RULE,
                    "",
                    "PROMPT",
                    item.candidate.prompt,
                    "",
                    "DOMAIN",
                    item.domain,
                    "",
                    "AFFORDANCES",
                    affordances,
                ]
            )
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def render_rejected_review(
    rejected: Sequence[RejectedAnnotation],
    *,
    requests: Sequence[GenerationRequest],
    affordance_ids: Sequence[str],
    annotator_count: int,
) -> str:
    """Render rejected prompts with every annotator decision and disagreement."""

    if annotator_count not in {1, 2}:
        raise ValueError("annotator_count must be one or two")
    requests_by_id = _requests_by_id(requests)
    ordered_affordance_ids = tuple(affordance_ids)
    blocks: list[str] = []
    for item in rejected:
        request = _request_for(item.candidate.request_id, requests_by_id)
        if len(item.annotator_outputs) != annotator_count:
            raise ValueError(
                f"rejected candidate {item.candidate.candidate_id} has "
                f"{len(item.annotator_outputs)} annotator outputs; expected {annotator_count}"
            )
        blocks.append(
            _render_rejected_block(
                item,
                request=request,
                affordance_ids=ordered_affordance_ids,
            )
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def write_annotation_reviews(
    *,
    requests_path: Path,
    annotated_candidates_path: Path,
    annotation_rejections_path: Path,
    accepted_review_path: Path,
    rejected_review_path: Path,
    affordance_ids: Sequence[str],
    annotator_count: int,
) -> tuple[int, int]:
    """Read canonical artifacts and atomically write both derived review files."""

    required_paths = (
        Path(requests_path),
        Path(annotated_candidates_path),
        Path(annotation_rejections_path),
    )
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"cannot render annotation review; missing artifacts: {missing}")

    requests = read_jsonl(required_paths[0], GenerationRequest)
    annotated = read_jsonl(required_paths[1], AnnotatedCandidate)
    rejected = read_jsonl(required_paths[2], RejectedAnnotation)
    order = {request.request_id: index for index, request in enumerate(requests)}
    if len(order) != len(requests):
        raise ValueError("generation requests contain duplicate request IDs")
    annotated = sorted(annotated, key=lambda item: _order(item.candidate.request_id, order))
    rejected = sorted(rejected, key=lambda item: _order(item.candidate.request_id, order))

    write_text(
        accepted_review_path,
        render_accepted_review(annotated, affordance_ids=affordance_ids),
    )
    write_text(
        rejected_review_path,
        render_rejected_review(
            rejected,
            requests=requests,
            affordance_ids=affordance_ids,
            annotator_count=annotator_count,
        ),
    )
    return len(annotated), len(rejected)


def _render_rejected_block(
    item: RejectedAnnotation,
    *,
    request: GenerationRequest,
    affordance_ids: Sequence[str],
) -> str:
    label_width = max(len("AFFORDANCE"), *(len(item) for item in affordance_ids))
    annotator_headers = [
        f"ANNOTATOR {index}" for index in range(1, len(item.annotator_outputs) + 1)
    ]
    decision_widths = [len(header) for header in annotator_headers]
    header_cells = [f"{'AFFORDANCE':<{label_width}}"] + [
        f"{header:<{width}}"
        for header, width in zip(annotator_headers, decision_widths, strict=True)
    ]
    if len(item.annotator_outputs) == 2:
        header_cells.append("AGREEMENT")
    table = ["   ".join(header_cells)]
    for affordance_id in affordance_ids:
        decisions = [_decision(output, affordance_id) for output in item.annotator_outputs]
        cells = [f"{affordance_id:<{label_width}}"] + [
            f"{decision:<{width}}"
            for decision, width in zip(decisions, decision_widths, strict=True)
        ]
        if len(decisions) == 2:
            if "unavailable" in decisions:
                agreement = "unavailable"
            else:
                agreement = "yes" if decisions[0] == decisions[1] else "NO"
            cells.append(agreement)
        table.append("   ".join(cells))

    failure_codes = "\n".join(f"- {code}" for code in item.failure_codes)
    return "\n".join(
        [
            _RULE,
            f"REQUEST {request.request_id} | REJECTED",
            f"Targets: {' + '.join(request.target_affordance_ids)}",
            f"Domain: {request.domain}",
            "",
            "PROMPT",
            item.candidate.prompt,
            "",
            "ANNOTATIONS",
            *table,
            "",
            "FAILURE CODES",
            failure_codes,
        ]
    )


def _decision(output: Annotation | None, affordance_id: str) -> str:
    if output is None:
        return "unavailable"
    try:
        return output.affordances[affordance_id]
    except KeyError as error:
        raise ValueError(f"annotator output is missing affordance {affordance_id!r}") from error


def _requests_by_id(requests: Sequence[GenerationRequest]) -> dict[str, GenerationRequest]:
    requests_by_id = {request.request_id: request for request in requests}
    if len(requests_by_id) != len(requests):
        raise ValueError("generation requests contain duplicate request IDs")
    return requests_by_id


def _request_for(
    request_id: str,
    requests_by_id: dict[str, GenerationRequest],
) -> GenerationRequest:
    try:
        return requests_by_id[request_id]
    except KeyError as error:
        raise ValueError(f"annotation references unknown request ID: {request_id}") from error


def _order(request_id: str, order: dict[str, int]) -> int:
    try:
        return order[request_id]
    except KeyError as error:
        raise ValueError(f"annotation references unknown request ID: {request_id}") from error


__all__ = [
    "render_accepted_review",
    "render_rejected_review",
    "write_annotation_reviews",
]
