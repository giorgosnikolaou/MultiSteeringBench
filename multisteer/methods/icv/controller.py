"""Compose ICVs and apply the paper's norm-preserving feature shift."""

from collections.abc import Mapping, Sequence
from typing import Any, Self

import torch
from pydantic import FiniteFloat, model_validator
from torch import Tensor

from multisteer.activations import ActivationSite
from multisteer.core import Identifier
from multisteer.steering import SteeringController, SteeringRequest
from multisteer.steering.operation import SteeringOperation


class ICVRequest(SteeringRequest):
    """Compose fitted task vectors with independently signed strengths."""

    scales: dict[Identifier, FiniteFloat]

    @model_validator(mode="after")
    def uses_all_fitted_sites(self) -> Self:
        if self.site_ids:
            raise ValueError("ICV applies every selected vector at all fitted sites")
        return self

    @property
    def targeted_attributes(self) -> tuple[Identifier, ...]:
        return tuple(self.scales)


class ICVOperation(SteeringOperation):
    """Shift by the composed ICV, then restore each token's original L2 norm."""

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
        del dtype
        self.register_buffer(
            "offset", torch.zeros(width, dtype=torch.float32, device=device), persistent=False
        )
        self.register_buffer(
            "epsilon", torch.full((), 1e-8, dtype=torch.float32, device=device), persistent=False
        )

    @torch.no_grad()
    def clear(self) -> None:
        self.offset.zero_()
        self.epsilon.fill_(1e-8)

    def forward(self, activation: Tensor, mask: Tensor, counts: Tensor) -> Tensor:
        del mask, counts
        hidden = activation.float()
        original_norm = torch.linalg.vector_norm(hidden, dim=-1, keepdim=True)
        shifted = hidden + self.offset
        shifted_norm = torch.linalg.vector_norm(shifted, dim=-1, keepdim=True)
        valid = shifted_norm > self.epsilon
        normalized = shifted * (original_norm / torch.maximum(shifted_norm, self.epsilon))
        return torch.where(valid, normalized, hidden).to(dtype=activation.dtype)


class ICVController(SteeringController):
    operation = ICVOperation

    def __init__(
        self,
        vectors: Mapping[str, Mapping[str, Tensor]],
        sites: Mapping[str, ActivationSite],
        request: ICVRequest,
        *,
        epsilon: float = 1e-8,
    ) -> None:
        if not request.scales:
            raise ValueError("ICV requires at least one requested attribute")
        unknown = request.scales.keys() - vectors.keys()
        if unknown:
            raise ValueError(f"ICV has no fitted vectors for attributes: {sorted(unknown)}")
        selected_sites = tuple(sorted(sites))
        offsets: dict[str, Tensor] = {}
        for site_id in selected_sites:
            parts = []
            for attribute in sorted(request.scales):
                if site_id not in vectors[attribute]:
                    raise ValueError(f"ICV has no vector for {attribute!r} at {site_id!r}")
                parts.append(float(request.scales[attribute]) * vectors[attribute][site_id].float())
            offsets[site_id] = torch.stack(parts).sum(dim=0)
        self._sites = tuple(sites[site_id] for site_id in selected_sites)
        self._offsets = offsets
        self._epsilon = float(epsilon)

    @property
    def sites(self) -> Sequence[ActivationSite]:
        return self._sites

    def states(self) -> dict[str, dict[str, Any]]:
        return {
            site_id: {"offset": offset, "epsilon": self._epsilon}
            for site_id, offset in self._offsets.items()
        }


__all__ = ["ICVController", "ICVOperation", "ICVRequest"]
