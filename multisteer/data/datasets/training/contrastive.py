"""Deterministic contrastive-pair views over an AttributeDataset."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from typing import Annotated

from pydantic import Field, StringConstraints

from multisteer.data.datasets.training.attribute import AttributeDataset
from multisteer.data.datasets.training.base import (
    AffordanceRecord,
    AttributeDefinition,
    FrozenModel,
    InstructionPair,
)


class ContrastivePair(FrozenModel):
    """A prompt and the matched instructions used for one contrast."""

    prompt_id: str = Field(min_length=1)
    attribute_id: str = Field(min_length=1)
    instruction_pair_id: str = Field(min_length=1)

    prompt: Annotated[str, StringConstraints(strip_whitespace=False, min_length=1)]
    positive_instruction: str = Field(min_length=1)
    negative_instruction: str = Field(min_length=1)

    @property
    def key(self) -> tuple[str, str, str]:
        return self.prompt_id, self.attribute_id, self.instruction_pair_id


def _instruction_pair(prompt_id: str, attribute: AttributeDefinition, seed: int) -> InstructionPair:
    digest = hashlib.sha256(f"{seed}\0{prompt_id}\0{attribute.id}".encode()).digest()
    index = int.from_bytes(digest[:8], "big") % len(attribute.instruction_pairs)
    return attribute.instruction_pairs[index]


def _render_instruction(
    template: str,
    *,
    record: AffordanceRecord,
    attribute: AttributeDefinition,
) -> str:
    """Fill an instruction template from prompt and attribute values.

    Attribute parameters take precedence over prompt metadata when names overlap.
    """
    template_values = {
        **record.model_dump(mode="python"),
        **attribute.parameters,
    }
    return template.format_map(template_values)


def contrastive_pair(
    record: AffordanceRecord, attribute: AttributeDefinition, *, seed: int = 8
) -> ContrastivePair:
    """The deterministic contrast for one prompt, without checking compatibility."""
    pair = _instruction_pair(record.prompt_id, attribute, seed)
    return ContrastivePair(
        prompt_id=record.prompt_id,
        attribute_id=attribute.id,
        instruction_pair_id=pair.id,
        prompt=record.prompt,
        positive_instruction=_render_instruction(pair.positive, record=record, attribute=attribute),
        negative_instruction=_render_instruction(pair.negative, record=record, attribute=attribute),
    )


class ContrastiveDataset:
    """Generate reproducible pairs without copying or persisting source prompts."""

    def __init__(self, source: AttributeDataset, *, seed: int = 8) -> None:
        self.source = source
        self.seed = seed

    def pairs_for(self, attribute_id: str) -> Iterator[ContrastivePair]:
        """Yield one deterministically sampled independent contrast per eligible prompt."""
        records = self.source.compatible_prompts((attribute_id,))
        attribute = self.source.attributes[attribute_id]
        for record in records:
            yield contrastive_pair(record, attribute, seed=self.seed)


__all__ = ["ContrastiveDataset", "ContrastivePair", "contrastive_pair"]
