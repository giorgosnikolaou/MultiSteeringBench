"""Interpret CAA requests and apply their composed activation offsets."""

from collections.abc import Mapping, Sequence
from typing import Any, Self

import torch
from pydantic import FiniteFloat, model_validator
from torch import Tensor

from multisteer.activations import ActivationSite
from multisteer.core import Identifier
from multisteer.steering import SteeringController, SteeringRequest
from multisteer.steering.operation import SteeringOperation


class CAARequest(SteeringRequest):
    scales: dict[Identifier, FiniteFloat]

    @model_validator(mode="after")
    def matching_attributes(self) -> Self:
        if self.scales.keys() != self.site_ids.keys():
            raise ValueError("`scales` and `site_ids` must reference the same attributes")
        return self


class AdditiveOperation(SteeringOperation):
    """Add one fixed offset, stored in the activation dtype, to every selected token."""

    width_dims = {"offset": 0}

    def __init__(
        self,
        width: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.width = width
        self.register_buffer(
            "offset", torch.zeros(width, dtype=dtype, device=device), persistent=False
        )

    def forward(self, activation: Tensor, mask: Tensor, counts: Tensor) -> Tensor:
        del mask, counts
        return activation + self.offset.to(dtype=activation.dtype)


class CAAController(SteeringController):
    operation = AdditiveOperation

    def __init__(
        self,
        vectors: Mapping[str, Mapping[str, Tensor]],
        sites: Mapping[str, ActivationSite],
        request: CAARequest,
    ) -> None:
        offsets: dict[str, Tensor] = {}
        for attribute in sorted(request.scales):
            scale = request.scales[attribute]
            for site_id in request.site_ids[attribute]:
                offset = scale * vectors[attribute][site_id]
                if site_id in offsets:
                    offsets[site_id].add_(offset)
                else:
                    offsets[site_id] = offset
        self._sites = tuple(sites[site_id] for site_id in offsets)
        self._offsets = offsets

    @property
    def sites(self) -> Sequence[ActivationSite]:
        return self._sites

    def states(self) -> dict[str, dict[str, Any]]:
        return {site_id: {"offset": offset} for site_id, offset in self._offsets.items()}


__all__ = ["AdditiveOperation", "CAAController", "CAARequest"]
