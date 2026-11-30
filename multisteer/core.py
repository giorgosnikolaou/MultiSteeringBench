"""Shared value-object base for validated boundary models."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class FrozenModel(BaseModel):
    """Immutable value object validated once at an input boundary."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        revalidate_instances="never",
        str_strip_whitespace=True,
    )


__all__ = ["FrozenModel", "Identifier"]
