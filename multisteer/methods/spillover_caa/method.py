"""Fit, persist, and restore spillover-aware CAA directions."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self

import torch
from pydantic import Field
from torch import Tensor

from multisteer.activations import ActivationDataset, ActivationSite
from multisteer.core import FrozenModel
from multisteer.methods.caa.controller import AdditiveOperation
from multisteer.methods.spillover_caa.controller import (
    SpilloverAwareCAAController,
    SpilloverAwareCAARequest,
)
from multisteer.methods.spillover_caa.extractor import SpilloverAwareCAAExtractor
from multisteer.registry import method
from multisteer.steering import SteeringMethod
from multisteer.steering.storage import load_method, save_method


class _Manifest(FrozenModel):
    schema_version: Literal[2] = 2
    method: Literal["spillover_caa"] = "spillover_caa"
    config: dict[str, Any] = Field(default_factory=dict)
    sites: tuple[ActivationSite, ...]
    directions: dict[str, dict[str, str]] = Field(min_length=1)


@method(name="spillover_caa")
class SpilloverAwareCAA(SteeringMethod[SpilloverAwareCAARequest]):
    request_type = SpilloverAwareCAARequest
    fit_reusable = True
    fit_model_dtype = False

    def __init__(self, pooling: Literal["last", "mean"] = "last") -> None:
        self.extractor = SpilloverAwareCAAExtractor(pooling=pooling)
        self.directions: dict[str, dict[str, Tensor]] = {}
        self.sites: dict[str, ActivationSite] = {}

    @property
    def pooling(self) -> Literal["last", "mean"]:
        return self.extractor.pooling

    def _require_fitted(self) -> None:
        if not self.directions:
            raise ValueError("spillover-aware CAA must be fitted or loaded before use")

    def fit(
        self,
        activations: Mapping[str, ActivationDataset],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Self:
        sites: dict[str, ActivationSite] = {}
        for attribute, dataset in activations.items():
            if dataset.manifest.attribute_id != attribute:
                raise ValueError(
                    f"activation mapping key {attribute!r} does not match "
                    f"dataset attribute {dataset.manifest.attribute_id!r}"
                )
            for site in dataset.manifest.sites:
                previous = sites.setdefault(site.id, site)
                if previous != site:
                    raise ValueError(f"conflicting definitions for activation site {site.id!r}")

        directions = self.extractor.extract(activations, device=device, dtype=dtype)
        self.directions = directions
        self.sites = {site_id: sites[site_id] for site_id in sorted(sites)}
        return self

    def build_controller(self, request: SpilloverAwareCAARequest) -> SpilloverAwareCAAController:
        self._require_fitted()
        return SpilloverAwareCAAController(self.directions, self.sites, request)

    def runtime_operation(self, request: SpilloverAwareCAARequest, *, max_attributes: int):
        del request, max_attributes
        return AdditiveOperation, {}

    def save(self, path: Path | str) -> None:
        self._require_fitted()
        tensors: dict[str, Tensor] = {}
        keys: dict[str, dict[str, str]] = {}
        for attribute, directions in sorted(self.directions.items()):
            keys[attribute] = {}
            for site_id, direction in sorted(directions.items()):
                key = f"direction_{len(tensors)}"
                keys[attribute][site_id] = key
                tensors[key] = direction
        manifest = _Manifest(
            config={"pooling": self.pooling},
            sites=tuple(self.sites[site_id] for site_id in sorted(self.sites)),
            directions=keys,
        )
        save_method(path, tensors, manifest.model_dump(mode="json"))

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Self:
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise ValueError("spillover-aware CAA fitted state requires a floating-point dtype")
        tensors, raw = load_method(path, device=device)
        manifest = _Manifest.model_validate(raw)
        result = cls(**manifest.config)
        result.sites = {site.id: site for site in manifest.sites}
        result.directions = {
            attribute: {site_id: tensors[key].float() for site_id, key in directions.items()}
            for attribute, directions in manifest.directions.items()
        }
        return result
