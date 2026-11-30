"""Common steering requests and information about a live forward pass."""

from dataclasses import dataclass
from typing import Literal

from pydantic import field_validator
from torch import Tensor

from multisteer.activations.models import ActivationSite
from multisteer.core import FrozenModel, Identifier


class SteeringRequest(FrozenModel):
    site_ids: dict[Identifier, tuple[Identifier, ...]]
    token_scope: Literal["last", "all"] = "last"

    @field_validator("site_ids")
    @classmethod
    def unique_sites(cls, value: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
        for attribute, sites in value.items():
            if not sites or len(sites) != len(set(sites)):
                raise ValueError(f"{attribute}: site_ids must be nonempty and unique")
        return value

    @property
    def targeted_attributes(self) -> tuple[Identifier, ...]:
        return tuple(self.site_ids)


@dataclass(frozen=True)
class SteeringContext:
    """Site and boolean [batch, current tokens] mask on the activation's device."""

    site: ActivationSite
    token_mask: Tensor
