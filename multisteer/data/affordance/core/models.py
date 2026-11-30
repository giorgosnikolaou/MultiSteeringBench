"""Strict shared model primitives for affordance construction."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, NonNegativeInt, StringConstraints

type NonBlankStr = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
type Sha256Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class StrictModel(BaseModel):
    """Base model for persisted records and service boundaries."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        validate_assignment=True,
        validate_default=True,
    )


__all__ = ["NonBlankStr", "NonNegativeInt", "Sha256Digest", "StrictModel"]
