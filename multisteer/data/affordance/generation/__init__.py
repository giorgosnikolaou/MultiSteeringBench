"""Prompt generation, validation, and orchestration."""

from multisteer.data.affordance.generation.generator import PromptGenerator
from multisteer.data.affordance.generation.planning import (
    format_generation_target,
    format_validation_rubric,
    plan_generation_requests,
    plan_targeted_requests,
)
from multisteer.data.affordance.generation.schemas import (
    Candidate,
    GenerationRequest,
    RejectedCandidate,
)
from multisteer.data.affordance.generation.validator import PromptValidator


def __getattr__(name: str):
    if name in {"GenerationPipeline", "GenerationRunResult"}:
        from multisteer.data.affordance.generation.pipeline import (
            GenerationPipeline,
            GenerationRunResult,
        )

        return {
            "GenerationPipeline": GenerationPipeline,
            "GenerationRunResult": GenerationRunResult,
        }[name]
    raise AttributeError(name)


__all__ = [
    "Candidate",
    "GenerationRequest",
    "GenerationPipeline",
    "GenerationRunResult",
    "PromptGenerator",
    "PromptValidator",
    "RejectedCandidate",
    "format_generation_target",
    "format_validation_rubric",
    "plan_generation_requests",
    "plan_targeted_requests",
]
