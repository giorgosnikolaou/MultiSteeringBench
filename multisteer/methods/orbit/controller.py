"""Request validation and the ORBIT inference-time rotation."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Self

import torch
from pydantic import Field, FiniteFloat, model_validator
from torch import Tensor

from multisteer.activations import ActivationSite
from multisteer.core import Identifier
from multisteer.methods.orbit.extractor import ORBITState
from multisteer.steering import SteeringController, SteeringRequest
from multisteer.steering.operation import SteeringOperation

GATE_STYLES = ("margin", "binary", "soft")


class ORBITRequest(SteeringRequest):
    """Select attributes, their polarity, and the paper's gate/boost settings."""

    weights: dict[Identifier, Literal[-1, 1]]
    gate_style: Literal["margin", "binary", "soft"] = "margin"
    threshold: FiniteFloat = Field(default=0.0, ge=0)
    soft_temperature: FiniteFloat = Field(default=1.0, gt=0)
    boost_coefficient: FiniteFloat = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def matching_attributes(self) -> Self:
        if self.site_ids:
            raise ValueError("ORBIT always uses all fitted sites; `site_ids` must be empty")
        return self

    @property
    def targeted_attributes(self) -> tuple[Identifier, ...]:
        return tuple(self.weights)


def orbit_gates(
    signed_projection: Tensor, selector: Tensor, threshold: Tensor, temperature: Tensor
) -> Tensor:
    """The paper's margin, binary and soft gates, selected by a one-hot ``selector``."""
    margin = torch.relu(-signed_projection - threshold)
    binary = (signed_projection < -threshold).to(dtype=torch.float32)
    soft = torch.sigmoid((-signed_projection - threshold) / temperature) * (signed_projection < 0)
    return selector[0] * margin + selector[1] * binary + selector[2] * soft


class ORBITOperation(SteeringOperation):
    """Joint-subspace rotation with optional contrastive boost, padded to a fixed capacity.

    Unused attribute rows have zero weight and zero axes, so their gates are zero and the
    zero basis columns leave the projection unchanged.
    """

    width_dims = {"basis": 0, "target_axes": 1, "boosts": 1}

    def __init__(
        self,
        width: int,
        *,
        max_attributes: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        del dtype
        self.width = width
        f32 = {"dtype": torch.float32, "device": device}
        self.register_buffer("basis", torch.zeros(width, 2 * max_attributes, **f32), False)
        self.register_buffer("target_axes", torch.zeros(max_attributes, width, **f32), False)
        self.register_buffer("boosts", torch.zeros(max_attributes, width, **f32), False)
        self.register_buffer("weights", torch.zeros(max_attributes, **f32), False)
        self.register_buffer("gate_selector", torch.zeros(3, **f32), False)
        self.register_buffer("threshold", torch.zeros((), **f32), False)
        self.register_buffer("temperature", torch.zeros((), **f32), False)
        self.register_buffer("boost_coefficient", torch.zeros((), **f32), False)
        self.register_buffer("epsilon", torch.zeros((), **f32), False)
        self.clear()

    @torch.no_grad()
    def clear(self) -> None:
        super().clear()
        self.gate_selector[0] = 1
        self.temperature.fill_(1.0)
        self.epsilon.fill_(1e-8)

    def forward(self, activation: Tensor, mask: Tensor, counts: Tensor) -> Tensor:
        del mask, counts
        original_dtype = activation.dtype
        hidden = activation.float()
        signed_axes = self.weights[:, None] * self.target_axes
        signed_projection = hidden @ signed_axes.T
        gates = orbit_gates(signed_projection, self.gate_selector, self.threshold, self.temperature)

        aggregate = gates @ signed_axes
        aggregate_norm = torch.linalg.vector_norm(aggregate, dim=-1, keepdim=True)
        active = aggregate_norm.squeeze(-1) > self.epsilon
        target = aggregate / torch.maximum(aggregate_norm, self.epsilon)

        coordinates = hidden @ self.basis
        inside = coordinates @ self.basis.T
        outside = hidden - inside

        target_inside = (target @ self.basis) @ self.basis.T
        target_inside_norm = torch.linalg.vector_norm(target_inside, dim=-1, keepdim=True)
        valid_target = target_inside_norm.squeeze(-1) > self.epsilon
        active = active & valid_target
        target_inside = target_inside / torch.maximum(target_inside_norm, self.epsilon)

        inside_norm = torch.linalg.vector_norm(inside, dim=-1, keepdim=True)
        rotated = torch.where(active.unsqueeze(-1), inside_norm * target_inside, inside)
        signed_boosts = self.weights[:, None] * self.boosts
        boost = self.boost_coefficient * (gates @ signed_boosts)
        rotated = rotated + boost
        changed = active | (torch.linalg.vector_norm(boost, dim=-1) > self.epsilon)
        edited = (rotated + outside).to(dtype=original_dtype)
        # Preserve true pass-through tokens bit-for-bit, including float64 inputs.
        return torch.where(changed.unsqueeze(-1), edited, activation)


class ORBITController(SteeringController):
    operation = ORBITOperation

    def __init__(
        self,
        planes: ORBITState,
        sites: Mapping[str, ActivationSite],
        request: ORBITRequest,
        *,
        svd_rtol: float = 1e-6,
        epsilon: float = 1e-8,
    ) -> None:
        if not request.weights:
            raise ValueError("ORBIT requires at least one requested attribute")
        attributes = tuple(sorted(request.weights))
        selected_sites = tuple(sorted(sites))
        for attribute in attributes:
            if attribute not in planes:
                raise ValueError(f"ORBIT has no fitted state for attribute {attribute!r}")
            for site_id in selected_sites:
                if site_id not in planes[attribute]:
                    raise ValueError(f"ORBIT has no fitted plane for {attribute!r} at {site_id!r}")
                if site_id not in sites:
                    raise ValueError(f"ORBIT has no activation-site metadata for {site_id!r}")

        selector = torch.zeros(3)
        selector[GATE_STYLES.index(request.gate_style)] = 1
        weights = torch.tensor(
            [request.weights[attribute] for attribute in attributes], dtype=torch.float32
        )
        prepared: dict[str, dict[str, Any]] = {}
        for site_id in selected_sites:
            plane_axes = [planes[attribute][site_id].axes.float() for attribute in attributes]
            widths = {axis.shape[-1] for axis in plane_axes}
            if len(widths) != 1:
                raise ValueError(f"{site_id}: fitted ORBIT planes have inconsistent widths")

            matrix = torch.cat(plane_axes).T
            u, singular_values, _ = torch.linalg.svd(matrix, full_matrices=False)
            cutoff = svd_rtol * singular_values[0]
            rank = int((singular_values > cutoff).sum().item())
            if rank == 0:
                raise ValueError(f"{site_id}: selected ORBIT planes have zero joint rank")

            prepared[site_id] = {
                "basis": u[:, :rank].contiguous(),
                "target_axes": torch.stack(
                    [planes[attribute][site_id].axes[0].float() for attribute in attributes]
                ),
                "boosts": torch.stack(
                    [planes[attribute][site_id].boost.float() for attribute in attributes]
                ),
                "weights": weights.to(device=matrix.device),
                "gate_selector": selector,
                "threshold": float(request.threshold),
                "temperature": float(request.soft_temperature),
                "boost_coefficient": float(request.boost_coefficient),
                "epsilon": float(epsilon),
            }

        self._sites = tuple(sites[site_id] for site_id in selected_sites)
        self._state = prepared
        self._attributes = len(attributes)
        self._selector = selector
        self._threshold = torch.tensor(float(request.threshold))
        self._temperature = torch.tensor(float(request.soft_temperature))

    @property
    def sites(self) -> Sequence[ActivationSite]:
        return self._sites

    def states(self) -> dict[str, dict[str, Any]]:
        return self._state

    def operation_options(self, site_id: str) -> dict[str, Any]:
        del site_id
        return {"max_attributes": self._attributes}

    def _gates(self, signed_projection: Tensor) -> Tensor:
        return orbit_gates(signed_projection, self._selector, self._threshold, self._temperature)


__all__ = ["ORBITController", "ORBITOperation", "ORBITRequest", "orbit_gates"]
