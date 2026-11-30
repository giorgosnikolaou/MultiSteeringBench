"""Fit a method from exact activation-bank entries recorded by extraction runs."""

import json
import logging
import time
from pathlib import Path
from typing import Any, Literal

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from pydantic import Field, model_validator
from transformers import set_seed

from multisteer.activations import ActivationDataset
from multisteer.core import FrozenModel
from multisteer.extract_activations import ModelConfig
from multisteer.methods.registry import MethodConfig, create_method
from multisteer.steering.profile import SteeringProfile

LOGGER = logging.getLogger(__name__)


class FitConfig(FrozenModel):
    method: MethodConfig
    model: ModelConfig
    steering_profile: SteeringProfile | None = None
    activation_reports: tuple[Path, ...] = Field(min_length=1)
    attribute_ids: Literal["all"] | tuple[str, ...] = "all"
    output: Path
    seed: int = 8

    @model_validator(mode="after")
    def unique_attributes(self):
        if self.steering_profile is not None:
            self.steering_profile.validate_model(self.model.model_args)
            if self.method.handler not in self.steering_profile.methods:
                raise ValueError(
                    f"method {self.method.handler!r} is absent from steering profile "
                    f"{self.steering_profile.id!r}"
                )
        if self.attribute_ids != "all" and (
            not self.attribute_ids or len(set(self.attribute_ids)) != len(self.attribute_ids)
        ):
            raise ValueError("attribute_ids must be nonempty and unique, or 'all'")
        return self


def resolve_config(config: DictConfig) -> FitConfig:
    """Apply the selected model profile's method defaults for standalone fitting."""
    raw = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    profile = raw.get("steering_profile")
    if profile:
        handler = raw["method"]["handler"]
        if handler not in profile["methods"]:
            raise ValueError(
                f"method {handler!r} is absent from steering profile {profile['id']!r}"
            )
        raw["method"] = OmegaConf.to_container(
            OmegaConf.merge(profile["methods"][handler].get("method", {}), raw["method"]),
            resolve=True,
        )
    return FitConfig.model_validate(raw)


def model_dtype(model_args: dict[str, Any]) -> torch.dtype:
    """The configured model dtype, which some methods use for their fitted tensors."""
    name = model_args.get("dtype", model_args.get("torch_dtype", "float32"))
    value = getattr(torch, str(name).removeprefix("torch."), None)
    if not isinstance(value, torch.dtype):
        raise ValueError(f"unsupported model dtype {name!r}")
    return value


def load_activation_reports(
    reports: tuple[Path, ...],
    attribute_ids: Literal["all"] | tuple[str, ...],
    *,
    pooling: str | None = None,
) -> dict[str, ActivationDataset]:
    """Load selected report entries and check pooling compatibility."""
    selected = None if attribute_ids == "all" else set(attribute_ids)
    entries: dict[str, dict[str, Any]] = {}
    for path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        for entry in report["entries"]:
            attribute = entry["attribute_id"]
            if selected is not None and attribute not in selected:
                continue
            previous = entries.setdefault(attribute, entry)
            if previous["fingerprint"] != entry["fingerprint"]:
                raise ValueError(f"conflicting activation entries for {attribute!r}")
    if selected is not None and (missing := selected - entries.keys()):
        raise ValueError(f"attributes missing from activation reports: {sorted(missing)}")
    if not entries:
        raise ValueError("no activation entries selected")
    datasets = {}
    for attribute, entry in sorted(entries.items()):
        dataset = ActivationDataset(entry["path"])
        if pooling == "mean" and dataset.manifest.positions != "all":
            raise ValueError(f"{attribute}: mean pooling requires activation.positions=all")
        datasets[attribute] = dataset
    return datasets


@hydra.main(version_base=None, config_path="../configs", config_name="fit")
def main(cfg: DictConfig) -> None:
    config = resolve_config(cfg)
    if config.output.exists():
        raise FileExistsError(f"method artifact already exists: {config.output}")
    set_seed(config.seed)
    method = create_method(config.method)
    method.parse_request(config.method.request)
    activations = load_activation_reports(
        config.activation_reports,
        config.attribute_ids,
        pooling=config.method.args.get("pooling", getattr(method, "pooling", None)),
    )
    # Fitting reads only saved activations; no model weights are loaded.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = model_dtype(config.model.model_args) if method.fit_model_dtype else torch.float32
    LOGGER.info("Fitting %s on %s using %s", type(method).__name__, list(activations), device)
    started = time.monotonic()
    method.fit(activations, device=device, dtype=dtype)
    method.save(config.output)
    LOGGER.info(
        "Fitting completed in %.1fs; saved method to %s", time.monotonic() - started, config.output
    )


if __name__ == "__main__":
    main()
