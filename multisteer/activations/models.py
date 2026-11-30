"""Typed contracts shared by activation collection and steering-vector fitting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator
from torch import Tensor

from multisteer.core import FrozenModel
from multisteer.data.datasets.training.contrastive import ContrastivePair


class ActivationSite(FrozenModel):
    """A model component whose token activation should be captured."""

    id: str = Field(min_length=1)
    module: str = Field(min_length=1)
    layer: int | None = Field(default=None, ge=0)
    component: Literal["residual", "attention", "mlp"]
    capture: Literal["input", "output"] = "output"


class ActivationRecord(FrozenModel):
    """Both activation branches and their exact contrastive source."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        revalidate_instances="never",
        arbitrary_types_allowed=True,
    )

    source: ContrastivePair
    positive_activations: Mapping[str, Tensor] = Field(min_length=1)
    negative_activations: Mapping[str, Tensor] = Field(min_length=1)
    positive_prompt_tokens: int | None = None
    negative_prompt_tokens: int | None = None
    # Present when extraction generated response tokens before replaying the full sequence.
    # Decoded texts make generated-completion examples behaviorally auditable.
    positive_response: str | None = None
    negative_response: str | None = None

    @model_validator(mode="after")
    def sites_align(self) -> ActivationRecord:
        if self.positive_activations.keys() != self.negative_activations.keys():
            raise ValueError("positive and negative activation sites must match")
        return self


@dataclass(frozen=True)
class ActivationSiteBatch:
    """Paired [batch, tokens, hidden] tensors, zero-padded past each branch's lengths."""

    positive: Tensor
    negative: Tensor
    positive_lengths: Tensor
    negative_lengths: Tensor


class ActivationArtifactManifest(FrozenModel):
    # Older bank entries may carry metadata such as file checksums.
    model_config = ConfigDict(extra="ignore")

    # Version 6 adds optional decoded branch responses. Version 5 remains readable.
    schema_version: Literal[5, 6] = 6
    model_id: str = Field(min_length=1)
    dataset_fingerprint: str = Field(min_length=1)
    attribute_id: str = Field(min_length=1)
    provenance: dict[str, Any]
    identity: dict[str, Any] = Field(default_factory=dict)
    record_count: int = Field(gt=0)
    contrastive_seed: int
    positions: Literal["last", "all"] = "last"
    response_tokens: int = Field(default=0, ge=0)
    sites: tuple[ActivationSite, ...] = Field(min_length=1)
    shards: tuple[str, ...]


__all__ = [
    "ActivationArtifactManifest",
    "ActivationRecord",
    "ActivationSite",
    "ActivationSiteBatch",
]
