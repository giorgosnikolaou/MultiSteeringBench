"""Compose CAA extraction and control, and persist the fitted state."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self

import torch
from pydantic import Field
from torch import Tensor

from multisteer.activations import ActivationDataset, ActivationSite
from multisteer.core import FrozenModel
from multisteer.methods.caa.controller import AdditiveOperation, CAAController, CAARequest
from multisteer.methods.caa.extractor import CAAExtractor
from multisteer.registry import method
from multisteer.steering import SteeringMethod
from multisteer.steering.storage import load_method, save_method


class _Manifest(FrozenModel):
    schema_version: Literal[3] = 3
    method: Literal["caa"] = "caa"
    config: dict[str, Any] = Field(default_factory=dict)
    sites: tuple[ActivationSite, ...]
    vectors: dict[str, dict[str, str]] = Field(min_length=1)


@method(name="caa")
class CAA(SteeringMethod[CAARequest]):
    request_type = CAARequest
    fit_reusable = True

    def __init__(self, pooling: Literal["last", "mean"] = "last") -> None:
        self.extractor = CAAExtractor(pooling=pooling)
        self.vectors: dict[str, dict[str, Tensor]] = {}
        self.sites: dict[str, ActivationSite] = {}

    @property
    def pooling(self) -> Literal["last", "mean"]:
        return self.extractor.pooling

    def _require_fitted(self) -> None:
        if not self.vectors:
            raise ValueError("CAA must be fitted or loaded before steering or saving")

    def fit(
        self,
        activations: Mapping[str, ActivationDataset],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Self:
        """Replace fitted state only after extraction succeeds."""
        vectors = self.extractor.extract(activations, device=device, dtype=dtype)
        sites = {
            site.id: site for dataset in activations.values() for site in dataset.manifest.sites
        }
        self.vectors, self.sites = vectors, sites
        return self

    def build_controller(self, request: CAARequest) -> CAAController:
        self._require_fitted()
        return CAAController(self.vectors, self.sites, request)

    def runtime_operation(self, request: CAARequest, *, max_attributes: int):
        del request, max_attributes
        return AdditiveOperation, {}

    def save(self, path: Path | str) -> None:
        self._require_fitted()
        tensors = {}
        keys = {}
        for attribute, vectors in sorted(self.vectors.items()):
            keys[attribute] = {}
            for site_id, vector in sorted(vectors.items()):
                key = f"vector_{len(tensors)}"
                keys[attribute][site_id] = key
                tensors[key] = vector
        manifest = _Manifest(
            config={"pooling": self.pooling},
            sites=tuple(self.sites.values()),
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
        tensors, raw = load_method(path, device=device)
        manifest = _Manifest.model_validate(raw)
        method = cls(**manifest.config)
        method.sites = {site.id: site for site in manifest.sites}
        method.vectors = {
            attribute: {site: tensors[key].to(dtype=dtype) for site, key in vectors.items()}
            for attribute, vectors in manifest.vectors.items()
        }
        return method
