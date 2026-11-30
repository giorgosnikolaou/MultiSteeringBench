"""Validated model-specific extraction and calibration profiles."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import Field, model_validator

from multisteer.activations import ActivationSite
from multisteer.config_resolvers import activation_sites
from multisteer.core import FrozenModel, Identifier


class LayerRange(FrozenModel):
    low: int = Field(ge=0)
    high: int = Field(ge=0)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.high < self.low:
            raise ValueError("layer range high must be greater than or equal to low")
        return self


class SiteTemplate(FrozenModel):
    id: str = Field(min_length=1)
    module: str = Field(min_length=1)
    layers: LayerRange
    component: Literal["residual", "attention", "mlp"]
    capture: Literal["input", "output"] = "output"


class MethodSteeringProfile(FrozenModel):
    activation_site_set: Identifier
    method: dict[str, Any] = Field(default_factory=dict)
    calibration: dict[str, Any] = Field(default_factory=dict)


class VLLMModelProfile(FrozenModel):
    """Declarative bridge from a checkpoint profile to its native vLLM class.

    Sites need no adapter: ``component: residual`` output sites read the residual
    stream, which vLLM decoder layers return as ``(delta, residual)``; every other
    site reads its module's leading output tensor or first input.
    """

    architecture: str = Field(min_length=1)
    base_class: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")
    hidden_size: str = Field(min_length=1)


class SteeringProfile(FrozenModel):
    id: Identifier
    model_id: str = Field(min_length=1)
    site_templates: dict[Identifier, tuple[SiteTemplate, ...]] = Field(min_length=1)
    site_sets: dict[Identifier, tuple[ActivationSite, ...]] = Field(min_length=1)
    methods: dict[Identifier, MethodSteeringProfile] = Field(min_length=1)
    vllm: VLLMModelProfile | None = None

    @model_validator(mode="after")
    def references_exist(self) -> Self:
        if self.site_templates.keys() != self.site_sets.keys():
            raise ValueError("site_templates and site_sets must define the same names")
        for name, sites in self.site_sets.items():
            if not sites or len({site.id for site in sites}) != len(sites):
                raise ValueError(f"site set {name!r} must be nonempty with unique IDs")
            expanded = activation_sites(
                [template.model_dump(mode="json") for template in self.site_templates[name]]
            )
            concrete = [site.model_dump(mode="json") for site in sites]
            if concrete != expanded:
                raise ValueError(f"site set {name!r} does not match its compact templates")
        for method, profile in self.methods.items():
            if profile.activation_site_set not in self.site_sets:
                raise ValueError(
                    f"{method}: unknown activation site set {profile.activation_site_set!r}"
                )
        return self

    def validate_model(self, model_args: dict[str, Any]) -> None:
        selected = model_args.get("pretrained_model_name_or_path")
        if selected != self.model_id:
            raise ValueError(
                f"steering profile {self.id!r} requires model {self.model_id!r}, not {selected!r}"
            )


__all__ = ["SteeringProfile", "VLLMModelProfile"]
