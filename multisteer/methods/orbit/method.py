"""Compose ORBIT extraction, control, and persistence."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self

import torch
from pydantic import Field

from multisteer.activations import ActivationDataset, ActivationSite
from multisteer.core import FrozenModel
from multisteer.methods.orbit.controller import ORBITController, ORBITOperation, ORBITRequest
from multisteer.methods.orbit.extractor import AttributePlane, ORBITExtractor, ORBITState
from multisteer.registry import method
from multisteer.steering import SteeringMethod
from multisteer.steering.storage import load_method, save_method


class _PlaneKeys(FrozenModel):
    axes: str
    boost: str


class _Manifest(FrozenModel):
    schema_version: Literal[3] = 3
    method: Literal["orbit"] = "orbit"
    config: dict[str, Any] = Field(default_factory=dict)
    sites: tuple[ActivationSite, ...]
    planes: dict[str, dict[str, _PlaneKeys]] = Field(min_length=1)


@method(name="orbit")
class ORBIT(SteeringMethod[ORBITRequest]):
    request_type = ORBITRequest
    fit_reusable = True
    fit_model_dtype = False

    def __init__(
        self,
        pooling: Literal["last", "mean"] = "last",
        svd_rtol: float = 1e-6,
        epsilon: float = 1e-8,
    ) -> None:
        if not torch.isfinite(torch.tensor(svd_rtol)) or not 0 < svd_rtol < 1:
            raise ValueError("ORBIT svd_rtol must be finite and between zero and one")
        self.extractor = ORBITExtractor(pooling=pooling, epsilon=epsilon)
        self.svd_rtol = float(svd_rtol)
        self.planes: ORBITState = {}
        self.sites: dict[str, ActivationSite] = {}

    @property
    def pooling(self) -> Literal["last", "mean"]:
        return self.extractor.pooling

    @property
    def epsilon(self) -> float:
        return self.extractor.epsilon

    def _require_fitted(self) -> None:
        if not self.planes:
            raise ValueError("ORBIT must be fitted or loaded before steering or saving")

    @staticmethod
    def _sites(activations: Mapping[str, ActivationDataset]) -> dict[str, ActivationSite]:
        sites: dict[str, ActivationSite] = {}
        for attribute in sorted(activations):
            dataset = activations[attribute]
            if dataset.manifest.attribute_id != attribute:
                raise ValueError(
                    f"activation mapping key {attribute!r} does not match "
                    f"dataset attribute {dataset.manifest.attribute_id!r}"
                )
            for site in dataset.manifest.sites:
                if site.id in sites and sites[site.id] != site:
                    raise ValueError(f"activation-site metadata conflicts for {site.id!r}")
                sites[site.id] = site
        return sites

    def fit(
        self,
        activations: Mapping[str, ActivationDataset],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Self:
        """Replace fitted state only after all extraction and metadata checks succeed."""
        sites = self._sites(activations)
        extracted = self.extractor.extract(activations, device=device, dtype=dtype)
        missing = {
            attribute: sorted(sites.keys() - values.keys())
            for attribute, values in extracted.items()
            if values.keys() != sites.keys()
        }
        if missing:
            raise ValueError(f"ORBIT attributes are missing fitted sites: {missing}")
        self.planes, self.sites = extracted, sites
        return self

    def build_controller(self, request: ORBITRequest) -> ORBITController:
        self._require_fitted()
        return ORBITController(
            self.planes,
            self.sites,
            request,
            svd_rtol=self.svd_rtol,
            epsilon=self.epsilon,
        )

    def runtime_operation(self, request: ORBITRequest, *, max_attributes: int):
        del request
        return ORBITOperation, {"max_attributes": max_attributes}

    def save(self, path: Path | str) -> None:
        self._require_fitted()
        tensors = {}
        keys: dict[str, dict[str, _PlaneKeys]] = {}
        for attribute, site_planes in sorted(self.planes.items()):
            keys[attribute] = {}
            for site_id, plane in sorted(site_planes.items()):
                axes_key = f"tensor_{len(tensors)}"
                tensors[axes_key] = plane.axes
                boost_key = f"tensor_{len(tensors)}"
                tensors[boost_key] = plane.boost
                keys[attribute][site_id] = _PlaneKeys(axes=axes_key, boost=boost_key)

        manifest = _Manifest(
            config={
                "pooling": self.pooling,
                "svd_rtol": self.svd_rtol,
                "epsilon": self.epsilon,
            },
            sites=tuple(self.sites[site_id] for site_id in sorted(self.sites)),
            planes=keys,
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
            raise ValueError("ORBIT fitted state requires a floating-point dtype")
        tensors, raw = load_method(path, device=device)
        manifest = _Manifest.model_validate(raw)
        result = cls(**manifest.config)
        result.sites = {site.id: site for site in manifest.sites}
        result.planes = {
            attribute: {
                site_id: AttributePlane(
                    axes=tensors[keys.axes].float(),
                    boost=tensors[keys.boost].float(),
                )
                for site_id, keys in site_planes.items()
            }
            for attribute, site_planes in manifest.planes.items()
        }
        return result


__all__ = ["ORBIT"]
