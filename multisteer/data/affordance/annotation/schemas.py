"""Durable records for prompt annotation."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from multisteer.data.affordance.core.models import NonBlankStr, StrictModel
from multisteer.data.affordance.generation.schemas import Candidate

type FieldDecision = Literal["yes", "no"]


class Annotation(StrictModel):
    affordances: dict[NonBlankStr, FieldDecision] = Field(min_length=1)


class AnnotatedCandidate(StrictModel):
    candidate: Candidate
    domain: NonBlankStr
    affordances: list[NonBlankStr]


class RejectedAnnotation(StrictModel):
    candidate: Candidate
    failure_codes: list[NonBlankStr] = Field(min_length=1)
    annotator_outputs: tuple[Annotation | None, ...]


__all__ = [
    "AnnotatedCandidate",
    "Annotation",
    "FieldDecision",
    "RejectedAnnotation",
]
