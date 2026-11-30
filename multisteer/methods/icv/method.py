"""Fit, persist, and restore paired In-Context Vectors."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self

import torch
from pydantic import Field
from torch import Tensor

from multisteer.activations import ActivationDataset, ActivationSite
from multisteer.core import FrozenModel
from multisteer.methods.icv.controller import ICVController, ICVOperation, ICVRequest
from multisteer.methods.icv.extractor import ICVExtractor
from multisteer.registry import method
from multisteer.steering import SteeringMethod
from multisteer.steering.storage import load_method, save_method


class _Manifest(FrozenModel):
    schema_version: Literal[1] = 1
    method: Literal["icv"] = "icv"
    config: dict[str, Any] = Field(default_factory=dict)
    sites: tuple[ActivationSite, ...]
    vectors: dict[str, dict[str, str]] = Field(min_length=1)


@method(name="icv")
class ICV(SteeringMethod[ICVRequest]):
    request_type = ICVRequest
    fit_reusable = True
    fit_model_dtype = False

    def __init__(
        self,
        pooling: Literal["last", "mean"] = "last",
        solver: Literal["dual", "svd"] = "dual",
        epsilon: float = 1e-8,
    ) -> None:
        self.extractor = ICVExtractor(pooling=pooling, solver=solver, epsilon=epsilon)
        self.vectors: dict[str, dict[str, Tensor]] = {}
        self.sites: dict[str, ActivationSite] = {}

    @property
    def pooling(self) -> Literal["last", "mean"]:
        return self.extractor.pooling

    @property
    def epsilon(self) -> float:
        return self.extractor.epsilon

    @property
    def solver(self) -> Literal["dual", "svd"]:
        return self.extractor.solver

    def _require_fitted(self) -> None:
        if not self.vectors:
            raise ValueError("ICV must be fitted or loaded before steering or saving")

    @staticmethod
    def _sites(activations: Mapping[str, ActivationDataset]) -> dict[str, ActivationSite]:
        sites: dict[str, ActivationSite] = {}
        for attribute, dataset in sorted(activations.items()):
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
        sites = self._sites(activations)
        vectors = self.extractor.extract(activations, device=device, dtype=dtype)
        missing = {
            attribute: sorted(sites.keys() - values.keys())
            for attribute, values in vectors.items()
            if values.keys() != sites.keys()
        }
        if missing:
            raise ValueError(f"ICV attributes are missing fitted sites: {missing}")
        self.vectors, self.sites = vectors, sites
        return self

    def build_controller(self, request: ICVRequest) -> ICVController:
        self._require_fitted()
        return ICVController(self.vectors, self.sites, request, epsilon=self.epsilon)

    def runtime_operation(self, request: ICVRequest, *, max_attributes: int):
        del request, max_attributes
        return ICVOperation, {}

    def save(self, path: Path | str) -> None:
        self._require_fitted()
        tensors: dict[str, Tensor] = {}
        keys: dict[str, dict[str, str]] = {}
        for attribute, vectors in sorted(self.vectors.items()):
            keys[attribute] = {}
            for site_id, vector in sorted(vectors.items()):
                key = f"vector_{len(tensors)}"
                keys[attribute][site_id] = key
                tensors[key] = vector
        manifest = _Manifest(
            config={
                "pooling": self.pooling,
                "solver": self.solver,
                "epsilon": self.epsilon,
            },
            sites=tuple(self.sites[site_id] for site_id in sorted(self.sites)),
            vectors=keys,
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
            raise ValueError("ICV fitted state requires a floating-point dtype")
        tensors, raw = load_method(path, device=device)
        manifest = _Manifest.model_validate(raw)
        result = cls(**manifest.config)
        result.sites = {site.id: site for site in manifest.sites}
        result.vectors = {
            attribute: {site_id: tensors[key].float() for site_id, key in vectors.items()}
            for attribute, vectors in manifest.vectors.items()
        }
        return result


__all__ = ["ICV"]
