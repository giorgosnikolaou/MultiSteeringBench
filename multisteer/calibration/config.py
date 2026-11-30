"""Configuration for a sequential joint calibration study."""

import logging
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, cast

from omegaconf import DictConfig, OmegaConf
from pydantic import Field, model_validator

from multisteer.calibration.feasibility import FeasibilityConfig
from multisteer.calibration.objective import ObjectiveConfig
from multisteer.core import FrozenModel, Identifier
from multisteer.data.datasets.registry import DataConfig
from multisteer.data.datasets.training import AttributeDefinition
from multisteer.evaluation.models import EvaluationConfig
from multisteer.extract_activations import CatalogConfig, ModelConfig
from multisteer.generation import (
    GenerationConfig,
    resolve_attributes,
    resolve_continuation_policy,
)
from multisteer.methods.registry import (
    MethodCalibration,
    MethodConfig,
    bind_method_active_attributes,
)
from multisteer.steering.profile import SteeringProfile

LOGGER = logging.getLogger(__name__)


class StudyConfig(FrozenModel):
    name: str = "joint_calibration"
    storage: str | None = None
    n_trials: int = Field(default=50, gt=0, strict=True)
    max_failed_trials: int | None = Field(default=None, gt=0, strict=True)
    sampler: dict[str, Any] = Field(
        default_factory=lambda: {
            "_target_": "optuna.samplers.TPESampler",
            "seed": 8,
            "n_startup_trials": 10,
            "n_ei_candidates": 24,
            "multivariate": False,
        }
    )
    initial_trials: tuple[dict[str, Any], ...] = ()

    @property
    def failed_trial_limit(self) -> int:
        """Return the independent terminal-failure budget for this study."""
        if self.max_failed_trials is not None:
            return self.max_failed_trials
        return 10

    def reached_stopping_limit(self, complete: int, failed: int) -> bool:
        """Stop after the success target, or a mature study with enough failures."""
        return complete >= self.n_trials or (
            complete + failed >= self.n_trials and failed >= self.failed_trial_limit
        )


class RecoveryConfig(FrozenModel):
    trial_max_attempts: int = 3
    eval_max_attempts: int = 3
    eval_retry_delay_s: float = 30


class CleanupConfig(FrozenModel):
    enabled: bool = False
    keep: Literal["all", "best", "top_k"] = "best"
    top_k: int = 3
    retain_failed_scratch: bool = True


class FinalValidationConfig(FrozenModel):
    """Re-evaluate the strongest search candidates on a larger prompt panel."""

    enabled: bool = True
    top_k: int = Field(default=10, gt=0, strict=True)
    max_prompts_per_attribute_set: int | None = Field(default=100, gt=0, strict=True)


class CalibrateConfig(FrozenModel):
    model: ModelConfig
    steering_profile: SteeringProfile | None = None
    method: MethodConfig
    catalog: CatalogConfig
    data: DataConfig
    attributes: dict[str, AttributeDefinition] = Field(min_length=1)
    fit_attribute_ids: tuple[Identifier, ...] | None = None
    mast: str | None = None
    activation_reports: tuple[Path, ...]
    output: Path
    fit_cache: Path = Path("artifacts/calibration/_fit-cache")
    evaluation: EvaluationConfig
    objective: ObjectiveConfig
    feasibility: FeasibilityConfig = Field(default_factory=FeasibilityConfig)
    search_space: dict[str, dict[str, Any]]
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    study: StudyConfig = Field(default_factory=StudyConfig)
    recovery: RecoveryConfig = Field(default_factory=RecoveryConfig)
    cleanup: CleanupConfig = Field(default_factory=CleanupConfig)
    final_validation: FinalValidationConfig = Field(default_factory=FinalValidationConfig)
    llm_api: dict[str, Any] = Field(default_factory=dict)
    judge_cache: Path = Path("artifacts/evaluation/judge-cache")
    fit_seed: int = 8
    dry_run: bool = False

    @model_validator(mode="after")
    def valid_search_stages(self):
        if self.steering_profile is not None:
            self.steering_profile.validate_model(self.model.model_args)
            if self.method.handler not in self.steering_profile.methods:
                raise ValueError(
                    f"method {self.method.handler!r} is absent from steering profile "
                    f"{self.steering_profile.id!r}"
                )
        if self.steering_profile is None or self.steering_profile.vllm is None:
            raise ValueError("calibration requires a steering profile with a `vllm` section")
        for name, entry in self.search_space.items():
            _validate_stage(name, entry)
            if "distribution" not in entry:
                raise ValueError(f"search parameter {name!r} has no distribution")
        fitting = self.fitting_attribute_ids
        if not fitting or len(set(fitting)) != len(fitting):
            raise ValueError("fit_attribute_ids must be nonempty and unique")
        if unknown := set(fitting) - self.catalog.attributes.keys():
            raise ValueError(f"unknown fitting attributes: {sorted(unknown)}")
        if missing := self.attributes.keys() - set(fitting):
            raise ValueError(
                f"active attributes must be included in fit_attribute_ids: {sorted(missing)}; "
                "set fit_attribute_ids=null to fit only the active attributes"
            )
        atwu = self.feasibility.atwu
        if atwu.metric not in self.evaluation.metrics:
            raise ValueError(f"ATWU feasibility metric is missing: {atwu.metric!r}")
        if self.evaluation.metrics[atwu.metric].handler != "repetitiveness":
            raise ValueError("ATWU feasibility metric must use the repetitiveness handler")
        condition_ids = {
            self.evaluation.baseline_id,
            self.objective.condition_id,
            atwu.prompted_condition_id,
        }
        if len(condition_ids) != 3:
            raise ValueError("baseline, steered, and prompted-reference condition IDs must differ")
        search_limit = self.generation.max_prompts_per_attribute_set
        validation_limit = self.final_validation.max_prompts_per_attribute_set
        if self.final_validation.enabled and (
            (search_limit is None and validation_limit is not None)
            or (
                search_limit is not None
                and validation_limit is not None
                and validation_limit < search_limit
            )
        ):
            raise ValueError("final validation cannot use fewer prompts than calibration search")
        return self

    @property
    def fitting_attribute_ids(self) -> tuple[Identifier, ...]:
        """Return the fitted class/direction basis without changing behavioral targets."""
        if self.fit_attribute_ids is not None:
            return self.fit_attribute_ids
        return tuple(self.attributes)


def _validate_stage(name: str, entry: dict[str, Any]) -> Literal["fit", "request"]:
    target = entry.get("target")
    if not isinstance(target, str):
        raise ValueError(f"search parameter {name!r} must define a target")
    if target.startswith("method.args."):
        inferred = "fit"
    elif target.startswith("method.request."):
        inferred = "request"
    else:
        raise ValueError(f"search parameter {name!r} must target method.args.* or method.request.*")
    declared = entry.get("stage", inferred)
    if declared not in ("fit", "request"):
        raise ValueError(f"search parameter {name!r} has invalid stage {declared!r}")
    if declared != inferred:
        raise ValueError(
            f"search parameter {name!r} declares stage {declared!r} "
            f"but targets the {inferred!r} stage"
        )
    broadcast = entry.get("broadcast")
    if broadcast not in (None, "active_attributes"):
        raise ValueError(f"search parameter {name!r} has invalid broadcast mode {broadcast!r}")
    return inferred


def materialize_parameter_value(
    entry: Mapping[str, Any], value: Any, attributes: Sequence[Identifier]
) -> Any:
    """Map an Optuna label to its runtime value and apply optional attribute broadcast."""

    if "values" in entry:
        value = entry["values"][value]
    if entry.get("broadcast") == "active_attributes":
        return {attribute: deepcopy(value) for attribute in attributes}
    return value


# The default point plus nine layers: TPE's ten start-up trials, spent on a layer profile.
LAYER_SWEEP_TRIALS = 10


def layer_sweep_points(
    default_point: Mapping[str, Any], space: Mapping[str, Any], layers: Mapping[str, int]
) -> list[dict[str, Any]]:
    """The default point at up to nine more layers, evenly spread over the layer choices.

    Layer parameters are categorical search parameters whose choices are profile sites.
    Ten evenly spaced positions are taken over the choices (ordered by layer); the one
    nearest the default layer is the default point itself. Per-attribute layer parameters
    (e.g. independent CAA layers) move together. Returns [] when there is no single layer
    to sweep: no layer parameter with a default, or layer parameters that disagree.
    """
    names = [
        name
        for name, entry in space.items()
        if entry["distribution"].get("_target_") == "optuna.distributions.CategoricalDistribution"
        and entry["distribution"].get("choices")
        and all(choice in layers for choice in entry["distribution"]["choices"])
    ]
    if not names or any(name not in default_point for name in names):
        return []
    first = names[0]
    choices = space[first]["distribution"]["choices"]
    if any(
        space[name]["distribution"]["choices"] != choices
        or default_point[name] != default_point[first]
        for name in names
    ):
        return []
    choices = sorted(choices, key=layers.__getitem__)
    if default_point[first] not in choices:
        raise ValueError(f"default {first}={default_point[first]!r} is not one of its choices")
    count = min(LAYER_SWEEP_TRIALS, len(choices))
    span = len(choices) - 1
    positions = [round(index * span / max(count - 1, 1)) for index in range(count)]
    start = choices.index(default_point[first])
    positions[min(range(count), key=lambda index: abs(positions[index] - start))] = start
    return [
        {**default_point, **dict.fromkeys(names, choices[position])}
        for position in sorted(set(positions))
        if position != start
    ]


def resolve_config(config: DictConfig) -> CalibrateConfig:
    """Expand selected attributes and shared search settings into a concrete experiment."""
    composed = "mast_definitions" in config
    config = resolve_attributes(config, required=True)
    raw = cast(dict[str, Any], OmegaConf.to_container(config, resolve=True, throw_on_missing=True))
    resolve_continuation_policy(raw["generation"], raw["attributes"])
    if not composed and "calibration" not in raw["method"]:
        return CalibrateConfig.model_validate(raw)
    explicit_settings = raw["method"].pop("calibration", ...)
    if profile := raw.get("steering_profile"):
        handler = raw["method"]["handler"]
        if handler not in profile["methods"]:
            raise ValueError(
                f"method {handler!r} is absent from steering profile {profile['id']!r}"
            )
        method_profile = profile["methods"][handler]
        raw["method"] = cast(
            dict[str, Any],
            OmegaConf.to_container(
                OmegaConf.merge(method_profile.get("method", {}), raw["method"]), resolve=True
            ),
        )
        if explicit_settings is ...:
            settings = method_profile.get("calibration", {})
        else:
            settings = explicit_settings
        # Persist only the selected method/site slice. Unrelated profile edits must not
        # invalidate an existing study.
        site_set = method_profile["activation_site_set"]
        raw["steering_profile"] = {
            **{key: profile[key] for key in ("id", "model_id")},
            "site_templates": {site_set: profile["site_templates"][site_set]},
            "site_sets": {site_set: profile["site_sets"][site_set]},
            "methods": {handler: method_profile},
            **({"vllm": profile["vllm"]} if profile.get("vllm") else {}),
        }
    else:
        settings = None if explicit_settings is ... else explicit_settings
    if raw.get("fit_attribute_ids") == "all":
        # Keep the scientific basis explicit in resolved and exported study configs.
        raw["fit_attribute_ids"] = list(raw["catalog"]["attributes"])
    calibration = MethodCalibration.model_validate(settings or {})

    attributes = {
        name: AttributeDefinition.model_validate(entry) for name, entry in raw["attributes"].items()
    }
    metrics = {}
    for name, entry in attributes.items():
        metrics[name] = entry.metric(raw.get("llm_api", {})).model_dump(mode="json")
    inputs = {
        name: {**entry.calibration.model_dump(), "metric": name}
        for name, entry in attributes.items()
    }
    raw["evaluation"] = OmegaConf.to_container(
        OmegaConf.merge({"metrics": metrics}, raw["evaluation"])
    )
    raw["objective"] = OmegaConf.to_container(OmegaConf.merge({"inputs": inputs}, raw["objective"]))

    generated: dict[str, dict[str, Any]] = {}
    generated_overrides: dict[str, dict[str, Any]] = {}
    parameter_aliases: dict[str, list[str]] = {}
    for stage_name in ("fit", "request"):
        stage = getattr(calibration, stage_name)
        entries = {
            **{name: {**entry, "stage": stage_name} for name, entry in stage.shared.items()},
            **{
                f"{name}.{attribute}": {
                    **entry,
                    "target": f"{entry['target']}.{attribute}",
                    "stage": stage_name,
                }
                for name, entry in stage.per_attribute.items()
                for attribute in attributes
            },
        }
        if duplicate := generated.keys() & entries.keys():
            raise ValueError(f"calibration parameter names must be unique: {sorted(duplicate)}")
        generated.update(entries)
        for name in stage.shared:
            parameter_aliases.setdefault(name, []).append(name)
        for name in stage.per_attribute:
            parameter_aliases.setdefault(name, []).extend(
                f"{name}.{attribute}" for attribute in attributes
            )
        generated_overrides.update(
            {name: stage.overrides[name] for name in entries if name in stage.overrides}
        )
    overrides = raw.get("search_space", {})
    method_defaults = OmegaConf.create({})
    default_point = {}
    space = {}
    for name in dict.fromkeys((*generated, *overrides)):
        entry = generated.get(name, {}).copy()
        # Method overrides refine generated shared and per-attribute parameters.
        method_override = generated_overrides.get(name, {})
        for override in (method_override, overrides.get(name, {})):
            distribution = override.get("distribution", {})
            # An explicit constructor replaces the distribution, including its old arguments.
            if "_target_" in distribution:
                if distribution["_target_"] != entry.get("distribution", {}).get("_target_"):
                    entry.pop("values", None)
                entry["distribution"] = distribution
            entry = cast(dict[str, Any], OmegaConf.to_container(OmegaConf.merge(entry, override)))
        entry["stage"] = _validate_stage(name, entry)
        parameter_default = None
        if "default" in entry:
            value = entry.pop("default")
            parameter_default = value
            value = materialize_parameter_value(entry, value, tuple(attributes))
            OmegaConf.update(
                method_defaults, entry["target"].removeprefix("method."), value, merge=False
            )
        # Entries without a distribution are fixed method defaults, not trial parameters.
        if "distribution" in entry:
            space[name] = entry
            if parameter_default is not None:
                default_point[name] = parameter_default
    initial_trials = []
    if calibration.enqueue_defaults:
        initial_trials.append(default_point)
    if calibration.layer_sweep:
        sites = (raw.get("steering_profile") or {}).get("site_sets", {}).values()
        layers = {site["id"]: site["layer"] for site_set in sites for site in site_set}
        sweep = layer_sweep_points(default_point, space, layers)
        if not calibration.enqueue_defaults or not sweep:
            LOGGER.warning(
                "layer_sweep is on but unused for method %r: %s; set it to false for this method",
                raw["method"]["handler"],
                "it sweeps the enqueued default point, but enqueue_defaults is off"
                if not calibration.enqueue_defaults
                else "it has no single layer parameter with a default",
            )
        else:
            initial_trials.extend(sweep)
    for template in calibration.initial_trials:
        point = default_point.copy()
        for name, value in template.items():
            expanded = parameter_aliases.get(name, [name])
            active = [parameter for parameter in expanded if parameter in space]
            if not active:
                raise ValueError(f"initial trial parameter {name!r} is not in the search space")
            point.update(dict.fromkeys(active, value))
        initial_trials.append(point)
    initial_trials.extend(raw["study"].get("initial_trials", []))
    raw["study"]["initial_trials"] = initial_trials
    raw["method"] = OmegaConf.to_container(OmegaConf.merge(method_defaults, raw["method"]))
    raw["method"] = bind_method_active_attributes(raw["method"], tuple(attributes)).model_dump(
        mode="python"
    )
    raw["search_space"] = space
    return CalibrateConfig.model_validate(raw)
