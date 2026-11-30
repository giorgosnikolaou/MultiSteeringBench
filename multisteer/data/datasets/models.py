"""Common records consumed by dataset loaders and steering methods."""

from typing import Annotated

from pydantic import StringConstraints, field_serializer, field_validator

from multisteer.core import FrozenModel, Identifier


class DatasetConfigError(ValueError):
    """The configured input cannot be used as an affordance dataset."""


class AffordanceRecord(FrozenModel):
    """A validated prompt; preserve the exact text sent to the model."""

    prompt_id: Identifier
    prompt: Annotated[str, StringConstraints(strip_whitespace=False, min_length=1)]
    domain: Identifier
    affordances: frozenset[Identifier]

    @field_serializer("affordances", when_used="json")
    def sorted_affordances(self, value: frozenset[str]) -> list[str]:
        """Keep persisted records and scientific identities independent of hash seed."""
        return sorted(value)

    @field_validator("prompt")
    @classmethod
    def nonblank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank")
        return value
