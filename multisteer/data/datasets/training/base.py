"""Validated boundary models for training data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, field_serializer, field_validator

from multisteer.core import FrozenModel, Identifier
from multisteer.data.datasets.models import AffordanceRecord, DatasetConfigError

if TYPE_CHECKING:
    from multisteer.evaluation.models import MetricConfig


class AttributeEvaluation(FrozenModel):
    """Metric settings; registry validation is deferred until scoring is requested."""

    handler: Identifier
    axis: Literal[2] = 2
    args: dict[str, Any] = Field(default_factory=dict)
    reporting: dict[str, Any] = Field(default_factory=dict)


class AttributeCalibration(FrozenModel):
    field: Identifier = "success_rate.mean"
    condition_id: Identifier | None = None
    where: dict[str, Any] = Field(default_factory=dict)


class InstructionPair(FrozenModel):
    id: Identifier
    positive: Identifier
    negative: Identifier


class PromptCompatibility(FrozenModel):
    requires_all: frozenset[Identifier] = frozenset()
    requires_any: frozenset[Identifier] = frozenset()
    prohibits: frozenset[Identifier] = frozenset()
    # An empty set accepts every domain.
    domains: frozenset[Identifier] = frozenset()

    @field_serializer("requires_all", "requires_any", "prohibits", "domains", when_used="json")
    def sorted_identifiers(self, value: frozenset[str]) -> list[str]:
        """Serialize set-valued constraints canonically for durable fingerprints."""
        return sorted(value)

    def accepts(self, affordances: frozenset[str], *, domain: str) -> bool:
        return (
            (not self.domains or domain in self.domains)
            and self.requires_all <= affordances
            and (not self.requires_any or bool(self.requires_any & affordances))
            and not bool(self.prohibits & affordances)
        )


class AttributeDefinition(FrozenModel):
    """One complete attribute catalog entry; its id is the catalog mapping key."""

    id: Identifier
    # One sentence stating the property a steered response has; judges read it verbatim.
    description: Identifier
    parameters: dict[Identifier, Any] = Field(default_factory=dict)
    instruction_pairs: tuple[InstructionPair, ...] = Field(min_length=1)
    prompt_compatibility: PromptCompatibility
    evaluation: AttributeEvaluation | None = None
    calibration: AttributeCalibration = Field(default_factory=AttributeCalibration)

    def metric(self, judge: dict[str, Any]) -> MetricConfig:
        """Build the canonical metric only in calibration/evaluation processes."""
        from multisteer.evaluation.models import MetricConfig

        if self.evaluation is None:
            raise ValueError(f"{self.id}: evaluation settings are missing")
        settings = self.evaluation.model_dump()
        if settings["handler"] == "attribute_rating":
            settings["args"].setdefault("judge", judge)
        return MetricConfig(attribute=self.id, **settings)

    @field_validator("instruction_pairs")
    @classmethod
    def pair_ids_are_unique(cls, pairs: tuple[InstructionPair, ...]) -> tuple[InstructionPair, ...]:
        pair_ids = tuple(pair.id for pair in pairs)
        if len(pair_ids) != len(set(pair_ids)):
            raise ValueError("instruction-pair IDs must be unique within an attribute")
        return pairs


__all__ = [
    "AffordanceRecord",
    "AttributeDefinition",
    "DatasetConfigError",
    "FrozenModel",
    "InstructionPair",
    "PromptCompatibility",
]
