"""Compose K-Steering fitting, control, and persistence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Self

import torch
from pydantic import Field

from multisteer.activations import ActivationDataset, ActivationSite
from multisteer.core import FrozenModel, Identifier
from multisteer.methods.k_steering.controller import (
    KSteeringController,
    KSteeringOperation,
    KSteeringRequest,
)
from multisteer.methods.k_steering.trainer import (
    NONE_ATTRIBUTE,
    KSteeringSiteState,
    load_training_activations,
    train_classifier,
)
from multisteer.registry import method
from multisteer.steering import SteeringMethod
from multisteer.steering.storage import load_method, save_method


class _StateKeys(FrozenModel):
    input_weight: str
    input_bias: str
    hidden_weight: str
    hidden_bias: str
    output_weight: str
    output_bias: str


class _Manifest(FrozenModel):
    schema_version: Literal[1] = 1
    method: Literal["k_steering"] = "k_steering"
    config: dict[str, Any] = Field(default_factory=dict)
    site: ActivationSite
    attributes: tuple[str, ...]
    common_prompt_count: int
    common_prompt_fingerprint: str
    state: _StateKeys


@method(name="k_steering")
class KSteering(SteeringMethod[KSteeringRequest]):
    """Steer with gradients of one joint nonlinear attribute classifier."""

    request_type = KSteeringRequest
    fit_reusable = True
    fit_model_dtype = False

    @classmethod
    def bind_active_attributes(
        cls,
        request: Mapping[str, Any],
        attributes: Sequence[Identifier],
    ) -> dict[str, Any]:
        return {**request, "target_attributes": list(attributes)}

    def __init__(
        self,
        fit_site_id: str = "residual_layer_16",
        hidden_dim: int = 256,
        seed: int = 8,
        epochs: int = 30,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        include_negative_class: bool = False,
    ) -> None:
        self.fit_site_id = fit_site_id
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.include_negative_class = include_negative_class
        self.state: KSteeringSiteState | None = None
        self.site: ActivationSite | None = None

    def _require_fitted(self) -> tuple[KSteeringSiteState, ActivationSite]:
        if self.state is None or self.site is None:
            raise ValueError("K-Steering must be fitted or loaded before steering or saving")
        return self.state, self.site

    def fit(
        self,
        activations: Mapping[str, ActivationDataset],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Self:
        del dtype
        matrix, labels, attributes, common_prompt_ids = load_training_activations(
            activations,
            self.fit_site_id,
            include_negative_class=self.include_negative_class,
        )
        self.state = train_classifier(
            matrix,
            labels,
            attributes,
            common_prompt_ids,
            site_id=self.fit_site_id,
            hidden_dim=self.hidden_dim,
            seed=self.seed,
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            device=device,
        )
        self.site = next(
            site
            for site in next(iter(activations.values())).manifest.sites
            if site.id == self.fit_site_id
        )
        return self

    def build_controller(self, request: KSteeringRequest) -> KSteeringController:
        state, site = self._require_fitted()
        if self.include_negative_class and NONE_ATTRIBUTE not in request.avoid_attributes:
            request = request.model_copy(
                update={"avoid_attributes": (*request.avoid_attributes, NONE_ATTRIBUTE)}
            )
        return KSteeringController(state, site, request)

    def runtime_operation(self, request: KSteeringRequest, *, max_attributes: int):
        # The classifier spans the fitted catalog (plus the optional none class), not just
        # the active attributes, so its class capacity is a fixed generous bound.
        del max_attributes
        options = {"hidden_dim": self.hidden_dim, "max_classes": 64, "steps": request.steps}
        return KSteeringOperation, options

    def _config(self) -> dict[str, Any]:
        return {
            "fit_site_id": self.fit_site_id,
            "hidden_dim": self.hidden_dim,
            "seed": self.seed,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "include_negative_class": self.include_negative_class,
        }

    def save(self, path: Path | str) -> None:
        state, site = self._require_fitted()
        names = (
            "input_weight",
            "input_bias",
            "hidden_weight",
            "hidden_bias",
            "output_weight",
            "output_bias",
        )
        tensors = {name: getattr(state, name) for name in names}
        manifest = _Manifest(
            config=self._config(),
            site=site,
            attributes=state.attributes,
            common_prompt_count=state.common_prompt_count,
            common_prompt_fingerprint=state.common_prompt_fingerprint,
            state=_StateKeys(**{name: name for name in names}),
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
        del dtype
        tensors, raw = load_method(path, device=device)
        manifest = _Manifest.model_validate(raw)
        result = cls(**manifest.config)
        result.site = manifest.site
        result.state = KSteeringSiteState(
            attributes=manifest.attributes,
            common_prompt_count=manifest.common_prompt_count,
            common_prompt_fingerprint=manifest.common_prompt_fingerprint,
            **{
                name: tensors[getattr(manifest.state, name)].float()
                for name in _StateKeys.model_fields
            },
        )
        return result


__all__ = ["KSteering"]
