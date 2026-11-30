"""One-shot prompt generation and semantic repair operations."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from string import Template

from pydantic import Field

from multisteer.data.affordance.core.models import NonBlankStr, StrictModel
from multisteer.data.affordance.generation.schemas import (
    Candidate,
    GenerationRequest,
    RejectedCandidate,
)
from multisteer.llm import StructuredLLMClient, StructuredRequest

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


class _GeneratedPrompt(StrictModel):
    prompt: NonBlankStr = Field(description="The standalone user request, without metadata.")


class PromptGenerator:
    """Perform exactly one generation API request per method call."""

    def __init__(
        self,
        *,
        client: StructuredLLMClient,
        reference_date: str,
        domain_descriptions: Mapping[str, str],
        affordance_targets: Mapping[str, str],
        hard_maximum_words: int,
        instructions: str | None = None,
        generate_template: str | None = None,
        repair_template: str | None = None,
        fresh_repair_template: str | None = None,
    ) -> None:
        self.client = client
        self.reference_date = reference_date
        self.domain_descriptions = dict(domain_descriptions)
        self.affordance_targets = dict(affordance_targets)
        self.hard_maximum_words = hard_maximum_words
        self.instructions = instructions or _read_template("generate_instructions.txt")
        self.generate_template = generate_template or _read_template("generate.txt")
        self.repair_template = repair_template or _read_template("repair.txt")
        self.fresh_repair_template = fresh_repair_template or _read_template(
            "repair_fresh_topic.txt"
        )

    def generate(
        self,
        request: GenerationRequest,
        *,
        correction_feedback: str | None = None,
    ) -> Candidate:
        api_request = self._request(
            request=request,
            rejected=None,
            fresh_topic=False,
            correction_feedback=correction_feedback,
        )
        result = self.client.complete(api_request)
        return Candidate.create(
            request_id=request.request_id,
            attempt=0,
            prompt=result.value.prompt,
            generation_request_hash=result.request_hash,
        )

    def repair(
        self,
        request: GenerationRequest,
        rejected: RejectedCandidate,
        *,
        fresh_topic: bool = False,
        correction_feedback: str | None = None,
    ) -> Candidate:
        attempt = rejected.candidate.attempt + 1
        api_request = self._request(
            request=request,
            rejected=rejected,
            fresh_topic=fresh_topic,
            correction_feedback=correction_feedback,
        )
        result = self.client.complete(api_request)
        return Candidate.create(
            request_id=request.request_id,
            attempt=attempt,
            prompt=result.value.prompt,
            generation_request_hash=result.request_hash,
        )

    def _request(
        self,
        *,
        request: GenerationRequest,
        rejected: RejectedCandidate | None,
        fresh_topic: bool,
        correction_feedback: str | None,
    ) -> StructuredRequest[_GeneratedPrompt]:
        values = {
            "affordance_targets": "\n\n".join(
                f"Target {index}:\n{self.affordance_targets[affordance_id]}"
                for index, affordance_id in enumerate(request.target_affordance_ids, start=1)
            ),
            "correction_section": _correction_section(correction_feedback),
            "diversity_assignment": request.diversity_assignment,
            "domain_description": self.domain_descriptions[request.domain],
            "hard_maximum_words": self.hard_maximum_words,
            "reference_date": self.reference_date,
        }
        if rejected is None:
            template = self.generate_template
        else:
            template = self.fresh_repair_template if fresh_topic else self.repair_template
            values.update(
                {
                    "failure_reason": rejected.failure_reason,
                    "rejected_prompt": rejected.candidate.prompt,
                    "repair_instruction": rejected.repair_instruction,
                }
            )
        return StructuredRequest(
            instructions=self.instructions,
            input_text=Template(template).substitute(values).strip(),
            response_model=_GeneratedPrompt,
        )


def _read_template(name: str) -> str:
    return (_TEMPLATE_DIR / name).read_text(encoding="utf-8").strip()


def _correction_section(feedback: str | None) -> str:
    return "" if feedback is None else f"Structural output correction:\n{feedback}"


__all__ = ["PromptGenerator"]
