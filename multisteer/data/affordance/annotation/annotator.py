"""One-shot blinded prompt annotation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from string import Template

from pydantic import Field

from multisteer.data.affordance.annotation.schemas import Annotation, FieldDecision
from multisteer.data.affordance.core.models import NonBlankStr, StrictModel
from multisteer.data.affordance.generation.schemas import Candidate
from multisteer.llm import (
    StructuredLLMClient,
    StructuredOutputError,
    StructuredRequest,
)

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


class _AnnotationDecision(StrictModel):
    field_id: NonBlankStr = Field(description="The supplied ID of the annotated affordance.")
    decision: FieldDecision = Field(description="Whether the annotated affordance applies.")


class _AnnotationOutput(StrictModel):
    affordances: list[_AnnotationDecision] = Field(
        min_length=1,
        description="One decision for every supplied affordance.",
    )


class PromptAnnotator:
    """Perform exactly one affordance annotation API request per call."""

    def __init__(
        self,
        *,
        client: StructuredLLMClient,
        affordance_rubrics: Mapping[str, str],
        instructions: str | None = None,
        annotate_template: str | None = None,
    ) -> None:
        self.client = client
        self.affordance_rubrics = dict(affordance_rubrics)
        self.instructions = Template(
            instructions or _read_template("annotate_instructions.txt")
        ).substitute(affordance_rubrics=_format_definitions(self.affordance_rubrics))
        self.annotate_template = annotate_template or _read_template("annotate.txt")

    def annotate(
        self,
        candidate: Candidate,
        *,
        correction_feedback: str | None = None,
    ) -> Annotation:
        result = self.client.complete(
            StructuredRequest(
                instructions=self.instructions,
                input_text=Template(self.annotate_template)
                .substitute(
                    candidate_prompt=candidate.prompt,
                    correction_section=_correction_section(correction_feedback),
                )
                .strip(),
                response_model=_AnnotationOutput,
            )
        )
        affordances = _collect_decisions(
            result.value.affordances,
            expected_ids=set(self.affordance_rubrics),
            request_hash=result.request_hash,
        )
        return Annotation(affordances=affordances)


def _collect_decisions(
    decisions: list[_AnnotationDecision],
    *,
    expected_ids: set[str],
    request_hash: str,
) -> dict[str, FieldDecision]:
    collected: dict[str, FieldDecision] = {}
    duplicates: list[str] = []
    for item in decisions:
        if item.field_id in collected:
            duplicates.append(item.field_id)
        collected[item.field_id] = item.decision
    if duplicates:
        raise StructuredOutputError(
            request_hash=request_hash,
            correction_feedback=f"Duplicate affordance IDs: {sorted(set(duplicates))}.",
        )
    received_ids = set(collected)
    if received_ids != expected_ids:
        missing = sorted(expected_ids - received_ids)
        unexpected = sorted(received_ids - expected_ids)
        raise StructuredOutputError(
            request_hash=request_hash,
            correction_feedback=(
                f"Missing affordance IDs: {missing}. Unexpected affordance IDs: {unexpected}."
            ),
        )
    return collected


def _format_definitions(definitions: Mapping[str, str]) -> str:
    return "\n\n".join(f"{identifier}:\n{value}" for identifier, value in definitions.items())


def _read_template(name: str) -> str:
    return (_TEMPLATE_DIR / name).read_text(encoding="utf-8").strip()


def _correction_section(feedback: str | None) -> str:
    return "" if feedback is None else f"Structural output correction:\n{feedback}"


__all__ = ["PromptAnnotator"]
