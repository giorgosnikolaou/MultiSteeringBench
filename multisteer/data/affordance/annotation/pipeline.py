"""Per-candidate single- and double-annotator policies."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

from multisteer.data.affordance.annotation.annotator import PromptAnnotator
from multisteer.data.affordance.annotation.schemas import (
    AnnotatedCandidate,
    Annotation,
    RejectedAnnotation,
)
from multisteer.data.affordance.generation.schemas import Candidate
from multisteer.llm import StructuredOutputError

LOGGER = logging.getLogger(__name__)


class AnnotationPipeline(ABC):
    """Annotate one candidate and apply an annotator agreement policy."""

    expected_annotators: int

    def __init__(
        self,
        *,
        annotators: Sequence[PromptAnnotator],
        max_structural_retries: int = 1,
    ) -> None:
        self.annotators = tuple(annotators)
        self.max_structural_retries = max_structural_retries
        if len(self.annotators) != self.expected_annotators:
            raise ValueError(
                f"{type(self).__name__} requires exactly {self.expected_annotators} annotators"
            )
        if max_structural_retries < 0:
            raise ValueError("max_structural_retries must be nonnegative")
        self.affordance_ids = tuple(self.annotators[0].affordance_rubrics)

    def annotate(
        self,
        candidate: Candidate,
        *,
        domain: str,
    ) -> AnnotatedCandidate | RejectedAnnotation:
        """Annotate one validator-accepted candidate whose domain is already established."""
        outputs = tuple(
            self._annotate_with_retries(annotator, candidate, annotator_index=index)
            for index, annotator in enumerate(self.annotators, start=1)
        )
        structural_failures = [
            f"ANNOTATOR_{index}_STRUCTURAL_FAILURE"
            for index, output in enumerate(outputs, start=1)
            if output is None
        ]
        if structural_failures:
            return RejectedAnnotation(
                candidate=candidate,
                failure_codes=structural_failures,
                annotator_outputs=outputs,
            )
        return self._decide(
            candidate,
            domain,
            tuple(output for output in outputs if output is not None),
        )

    @abstractmethod
    def _decide(
        self,
        candidate: Candidate,
        domain: str,
        outputs: tuple[Annotation, ...],
    ) -> AnnotatedCandidate | RejectedAnnotation:
        """Apply the concrete one- or two-annotator acceptance policy."""

    def _annotate_with_retries(
        self,
        annotator: PromptAnnotator,
        candidate: Candidate,
        *,
        annotator_index: int,
    ) -> Annotation | None:
        correction_feedback: str | None = None
        for retry_index in range(self.max_structural_retries + 1):
            try:
                return annotator.annotate(
                    candidate,
                    correction_feedback=correction_feedback,
                )
            except StructuredOutputError as error:
                if retry_index == self.max_structural_retries:
                    LOGGER.warning(
                        "Annotation structural retries exhausted candidate_id=%s "
                        "annotator_index=%d errors=%d",
                        candidate.candidate_id,
                        annotator_index,
                        retry_index + 1,
                    )
                    return None
                correction_feedback = (
                    f"Correction attempt {retry_index + 1}: {error.correction_feedback}"
                )
        raise RuntimeError("unreachable annotation structural retry state")

    def _accepted(
        self,
        candidate: Candidate,
        domain: str,
        annotation: Annotation,
    ) -> AnnotatedCandidate:
        return AnnotatedCandidate(
            candidate=candidate,
            domain=domain,
            affordances=[
                field_id
                for field_id in self.affordance_ids
                if annotation.affordances[field_id] == "yes"
            ],
        )


class SingleAnnotatorPipeline(AnnotationPipeline):
    """Accept every candidate that receives one structurally complete annotation."""

    expected_annotators = 1

    def _decide(
        self,
        candidate: Candidate,
        domain: str,
        outputs: tuple[Annotation, ...],
    ) -> AnnotatedCandidate | RejectedAnnotation:
        return self._accepted(candidate, domain, outputs[0])


class DoubleAnnotatorPipeline(AnnotationPipeline):
    """Accept candidates only when two complete blinded annotations agree."""

    expected_annotators = 2

    def _decide(
        self,
        candidate: Candidate,
        domain: str,
        outputs: tuple[Annotation, ...],
    ) -> AnnotatedCandidate | RejectedAnnotation:
        first, second = outputs
        failure_codes = [
            f"{_code(field_id)}_DISAGREEMENT"
            for field_id in self.affordance_ids
            if first.affordances[field_id] != second.affordances[field_id]
        ]
        if failure_codes:
            return RejectedAnnotation(
                candidate=candidate,
                failure_codes=failure_codes,
                annotator_outputs=outputs,
            )
        return self._accepted(candidate, domain, first)


def _code(identifier: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", identifier).strip("_").upper() or "UNKNOWN"


__all__ = ["AnnotationPipeline", "DoubleAnnotatorPipeline", "SingleAnnotatorPipeline"]
