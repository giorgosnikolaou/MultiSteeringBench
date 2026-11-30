"""Apply inverse-Gram correction to jointly requested CAA directions."""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Self

import torch
from pydantic import Field, FiniteFloat, model_validator
from torch import Tensor

from multisteer.activations import ActivationSite
from multisteer.core import Identifier
from multisteer.methods.caa.controller import AdditiveOperation
from multisteer.steering import SteeringController, SteeringRequest


class SpilloverAwareCAARequest(SteeringRequest):
    """A preference vector over an explicit same-site correction basis."""

    preferences: dict[Identifier, FiniteFloat]
    strength: Annotated[FiniteFloat, Field(ge=0)] = 1.0
    regularization: Annotated[FiniteFloat, Field(ge=0)] = 0.0

    @model_validator(mode="after")
    def valid_basis(self) -> Self:
        if not self.preferences and not self.site_ids:
            return self
        if unknown := self.preferences.keys() - self.site_ids.keys():
            raise ValueError(
                f"preferences reference attributes outside the control basis: {sorted(unknown)}"
            )
        placements = {sites for sites in self.site_ids.values()}
        if len(placements) != 1 or any(len(sites) != 1 for sites in placements):
            raise ValueError("all spillover-aware CAA controls must use one shared site")
        return self

    @property
    def targeted_attributes(self) -> tuple[Identifier, ...]:
        return tuple(self.preferences)


class SpilloverAwareCAAController(SteeringController):
    """Prepare one corrected, immutable offset for each selected activation site."""

    operation = AdditiveOperation

    def __init__(
        self,
        directions: Mapping[str, Mapping[str, Tensor]],
        sites: Mapping[str, ActivationSite],
        request: SpilloverAwareCAARequest,
    ) -> None:
        if not request.site_ids:
            raise ValueError("spillover-aware CAA requires a nonempty control basis")
        site_id = next(iter(request.site_ids.values()))[0]
        if site_id not in sites:
            raise KeyError(f"unknown activation site {site_id!r}")

        entries: list[tuple[str, float, Tensor]] = []
        for attribute in sorted(request.site_ids):
            if attribute not in directions:
                raise KeyError(f"unknown fitted attribute {attribute!r}")
            if site_id not in directions[attribute]:
                raise KeyError(f"{attribute!r} has no fitted direction at site {site_id!r}")
            entries.append(
                (
                    attribute,
                    float(request.strength) * float(request.preferences.get(attribute, 0.0)),
                    directions[attribute][site_id],
                )
            )

        attributes = tuple(item[0] for item in entries)
        vectors = tuple(item[2] for item in entries)
        devices = {vector.device for vector in vectors}
        dtypes = {vector.dtype for vector in vectors}
        widths = {vector.shape for vector in vectors}
        if len(devices) != 1 or len(dtypes) != 1 or len(widths) != 1:
            raise ValueError(f"{site_id}: direction device, dtype, and shape must match")
        if any(vector.ndim != 1 for vector in vectors):
            raise ValueError(f"{site_id}: steering directions must be one-dimensional")

        # The paper defines D with directions as columns and G = D^T D. Work in
        # float32 even when the model runs in a lower-precision dtype.
        matrix = torch.stack(vectors, dim=1).to(dtype=torch.float32)
        gram = matrix.mT @ matrix
        system = gram
        if request.regularization:
            system = gram + float(request.regularization) * torch.eye(
                len(entries), device=gram.device, dtype=gram.dtype
            )
        weights = torch.tensor(
            [item[1] for item in entries], device=matrix.device, dtype=torch.float32
        )
        try:
            solved = torch.linalg.solve(system, weights)
        except RuntimeError as exc:
            raise ValueError(
                f"{site_id}: direction Gram matrix is singular; use positive regularization"
            ) from exc
        if not torch.isfinite(solved).all():
            raise ValueError(
                f"{site_id}: inverse-Gram coefficients are non-finite; use positive regularization"
            )

        offset = (matrix @ solved).detach().clone()
        self._sites = (sites[site_id],)
        self._offsets = {site_id: offset}
        # Diagnostics are snapshots and cannot alter the prepared offsets.
        self.gram_matrices = {site_id: gram.detach().clone()}
        self.coefficients = {
            site_id: dict(
                zip(attributes, (float(value) for value in solved.detach().cpu()), strict=True)
            )
        }

    @property
    def sites(self) -> Sequence[ActivationSite]:
        return self._sites

    def states(self) -> dict[str, dict[str, Any]]:
        return {site_id: {"offset": offset} for site_id, offset in self._offsets.items()}
