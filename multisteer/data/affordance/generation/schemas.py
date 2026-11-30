"""Durable records and deterministic identities for prompt generation."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints

from multisteer.data.affordance.core.models import (
    NonBlankStr,
    NonNegativeInt,
    Sha256Digest,
    StrictModel,
)
from multisteer.hashing import canonical_json, compute_content_hash, normalize_prompt, sha256_text

type ContentHash = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
type CandidateId = Annotated[str, StringConstraints(pattern=r"^candidate-[0-9a-f]{64}$")]
type DecisionStatus = Literal["pass", "fail", "uncertain"]


def compute_candidate_id(
    *,
    request_id: str,
    attempt: int,
    generation_request_hash: str,
    content_hash: str,
) -> str:
    """Compute the deterministic identity of one generated candidate."""

    digest = sha256_text(
        canonical_json(
            {
                "attempt": attempt,
                "content_hash": content_hash,
                "generation_request_hash": generation_request_hash,
                "request_id": request_id,
            }
        )
    )
    return f"candidate-{digest}"


class GenerationRequest(StrictModel):
    request_id: NonBlankStr
    domain: NonBlankStr
    target_affordance_ids: tuple[NonBlankStr, ...] = Field(min_length=1)
    diversity_assignment: NonBlankStr


class Candidate(StrictModel):
    candidate_id: CandidateId
    request_id: NonBlankStr
    attempt: NonNegativeInt
    prompt: NonBlankStr
    content_hash: ContentHash
    generation_request_hash: Sha256Digest

    @classmethod
    def create(
        cls,
        *,
        request_id: str,
        attempt: int,
        prompt: str,
        generation_request_hash: str,
    ) -> Self:
        prompt = normalize_prompt(prompt)
        content_hash = compute_content_hash(prompt)
        return cls(
            candidate_id=compute_candidate_id(
                request_id=request_id,
                attempt=attempt,
                generation_request_hash=generation_request_hash,
                content_hash=content_hash,
            ),
            request_id=request_id,
            attempt=attempt,
            prompt=prompt,
            content_hash=content_hash,
            generation_request_hash=generation_request_hash,
        )


class RejectedCandidate(StrictModel):
    candidate: Candidate
    check_statuses: dict[NonBlankStr, DecisionStatus] = Field(min_length=1)
    failure_codes: list[NonBlankStr] = Field(min_length=1)
    failure_reason: NonBlankStr
    repair_instruction: NonBlankStr
    validation_request_hash: Sha256Digest | None


__all__ = [
    "Candidate",
    "CandidateId",
    "ContentHash",
    "DecisionStatus",
    "GenerationRequest",
    "RejectedCandidate",
    "compute_candidate_id",
    "compute_content_hash",
    "normalize_prompt",
]
