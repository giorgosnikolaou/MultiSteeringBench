"""Shared preparation and rendering for instruction-conditioned system prompts."""

from collections.abc import Sequence

from multisteer.data.datasets.models import AffordanceRecord
from multisteer.data.datasets.training import (
    AttributeDataset,
    AttributeDefinition,
    ContrastiveDataset,
)
from multisteer.data.datasets.training.contrastive import contrastive_pair


def system_with_instructions(system_prompt: str, instructions: Sequence[str]) -> str:
    """Append rendered attribute instructions using the contrastive prompt layout."""
    instruction = "\n\n".join(instructions)
    if not instruction:
        return system_prompt
    return f"{system_prompt}\n\n{instruction}" if system_prompt else instruction


def materialize_positive_instructions(
    dataset: AttributeDataset,
    prompts: Sequence[AffordanceRecord],
    attributes: Sequence[str],
    *,
    seed: int = 8,
) -> dict[str, dict[str, str]]:
    """Resolve one reproducible positive instruction per prompt and attribute.

    The result preserves ``attributes`` order. Every selected prompt must be jointly
    compatible with every requested attribute, which keeps missing instructions from
    being silently omitted during prompt rendering.
    """

    ordered = tuple(attributes)
    if not ordered or len(ordered) != len(set(ordered)):
        raise ValueError("positive-instruction attributes must be nonempty and unique")
    prompt_ids = {prompt.prompt_id for prompt in prompts}
    if len(prompt_ids) != len(prompts):
        raise ValueError("positive-instruction prompts must have unique IDs")
    contrastive = ContrastiveDataset(dataset, seed=seed)
    result: dict[str, dict[str, str]] = {}
    for attribute in ordered:
        instructions = {
            pair.prompt_id: pair.positive_instruction
            for pair in contrastive.pairs_for(attribute)
            if pair.prompt_id in prompt_ids
        }
        if instructions.keys() != prompt_ids:
            missing = sorted(prompt_ids - instructions.keys())
            raise ValueError(
                f"{attribute}: positive instructions do not cover the prompt panel: {missing}"
            )
        result[attribute] = instructions
    return result


def positive_instructions_for_any_prompt(
    attributes: Sequence[AttributeDefinition],
    prompts: Sequence[AffordanceRecord],
    *,
    seed: int = 8,
) -> dict[str, dict[str, str]]:
    """The same per-prompt instruction choice, for prompts without affordance labels.

    Utility benchmarks (math, knowledge questions) carry no affordances, so the
    compatibility check of ``materialize_positive_instructions`` cannot apply.
    """
    ids = [attribute.id for attribute in attributes]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("positive-instruction attributes must be nonempty and unique")
    if len({prompt.prompt_id for prompt in prompts}) != len(prompts):
        raise ValueError("positive-instruction prompts must have unique IDs")
    return {
        attribute.id: {
            prompt.prompt_id: contrastive_pair(prompt, attribute, seed=seed).positive_instruction
            for prompt in prompts
        }
        for attribute in attributes
    }


__all__ = [
    "materialize_positive_instructions",
    "positive_instructions_for_any_prompt",
    "system_with_instructions",
]
