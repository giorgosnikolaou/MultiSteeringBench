"""Generate saved responses for evaluation, from Python or a Hydra configuration."""

import logging
import random
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import hydra
import yaml
from omegaconf import DictConfig, OmegaConf
from pydantic import Field, model_validator

from multisteer.core import FrozenModel, Identifier
from multisteer.data.datasets.models import AffordanceRecord
from multisteer.data.datasets.training import AttributeDataset
from multisteer.evaluation.models import Condition
from multisteer.extract_activations import ModelConfig
from multisteer.methods.registry import MethodConfig
from multisteer.model.client import ModelWorker, VLLMEngineConfig, steering_plan
from multisteer.steering.profile import SteeringProfile

LOGGER = logging.getLogger(__name__)


class GenerationConfig(FrozenModel):
    vllm: VLLMEngineConfig = Field(default_factory=VLLMEngineConfig)
    max_prompts_per_attribute_set: int | None = Field(default=100, gt=0, strict=True)
    selection_seed: int = 8
    seed: int = 8
    batch_size: int = Field(default=64, gt=0)
    samples_per_prompt: int = Field(default=1, gt=0)
    max_input_tokens: int | None = Field(default=None, gt=0)
    # "off" caps every response at args.max_new_tokens. "eos" lets responses that hit
    # that cap continue until EOS or max_total_new_tokens.
    continuation_mode: Literal["off", "eos"] = "off"
    max_total_new_tokens: int = Field(default=1024, gt=0)
    args: dict[str, Any] = Field(
        default_factory=lambda: {
            "max_new_tokens": 256,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
        }
    )


def resolve_attributes(config: DictConfig, *, required: bool = False) -> DictConfig:
    """Resolve a CLI selection once; expanded saved configs replay without the catalog of cases."""
    config = cast(DictConfig, OmegaConf.create(config))
    OmegaConf.set_struct(config, False)
    definitions = config.pop("mast_definitions", None)
    selected = config.get("attributes")
    case = config.get("mast")
    if definitions is not None and case is not None:
        if selected is not None:
            raise ValueError("choose either mast or attributes, not both")
        if not isinstance(case, str) or case not in definitions:
            raise ValueError(f"mast must name one known case; choices: {', '.join(definitions)}")
        names = list(definitions[case])
        if not names or len(names) != len(set(names)):
            raise ValueError(f"{case}: attributes must be nonempty and unique")
        if unknown := set(names) - config.catalog.attributes.keys():
            raise ValueError(f"unknown attributes: {sorted(unknown)}")
        selected = {name: config.catalog.attributes[name] for name in names}
    if selected is None:
        selected = {}
    if not isinstance(selected, (dict, DictConfig)):
        raise ValueError("attributes must select named attribute configs")
    if required and not selected:
        raise ValueError("select one mast case or attributes=[category/name,...]")
    if unknown := set(selected) - config.catalog.attributes.keys():
        raise ValueError(f"unknown attributes: {sorted(unknown)}")
    for left, right in config.catalog.incompatible_attribute_pairs:
        if left in selected and right in selected:
            raise ValueError(f"selected attributes are incompatible: {left}/{right}")
    for name, entry in selected.items():
        if entry.get("id", name) != name:
            raise ValueError(f"{name}: attribute ID must match its mapping key")
    config.attributes = {name: {**entry, "id": name} for name, entry in selected.items()}
    # Attribute overrides must also reach compatibility checks and scorer descriptions.
    config.catalog.attributes = OmegaConf.merge(config.catalog.attributes, config.attributes)
    return config


def resolve_continuation_policy(generation: dict[str, Any], attributes: dict[str, Any]) -> None:
    """Resolve the shared response-completion policy from the active attribute set."""
    mode = generation.get("continuation_mode", "off")
    if mode == "auto":
        generation["continuation_mode"] = "eos" if "json" in attributes else "off"
    elif mode not in {"off", "eos"}:
        raise ValueError("continuation_mode must be auto, off, or eos")


def select_prompts(
    dataset: AttributeDataset,
    attributes: tuple[str, ...],
    config: GenerationConfig,
) -> tuple[tuple[AffordanceRecord, ...], dict[str, Any]]:
    """Select a reproducible panel that keeps the eligible prompts' domain mixture."""
    eligible = tuple(dataset.compatible_prompts(attributes))
    if not eligible:
        raise ValueError("no prompts compatible with the selected attribute set")
    limit = config.max_prompts_per_attribute_set
    count = len(eligible) if limit is None else min(limit, len(eligible))
    rng = random.Random(config.selection_seed)

    def proportional(rows: Sequence[AffordanceRecord], requested: int) -> list[AffordanceRecord]:
        domains: dict[str, list[AffordanceRecord]] = defaultdict(list)
        for row in rows:
            domains[row.domain].append(row)
        quotas = {
            domain: len(values) * requested // len(rows) for domain, values in domains.items()
        }
        remainder = requested - sum(quotas.values())
        ranked = sorted(
            domains, key=lambda domain: (-(len(domains[domain]) * requested % len(rows)), domain)
        )
        for domain in ranked[:remainder]:
            quotas[domain] += 1
        return [
            prompt
            for domain in sorted(domains)
            for prompt in rng.sample(domains[domain], quotas[domain])
        ]

    chosen = proportional(eligible, count)
    prompts = tuple(
        sorted(
            chosen,
            key=lambda p: p.prompt_id,
        )
    )
    shortfall = max(0, limit - len(eligible)) if limit is not None else 0
    if shortfall:
        LOGGER.warning("Requested %s prompts; only %s are jointly eligible", limit, len(eligible))
    selected_by_domain = Counter(p.domain for p in prompts)
    available_by_domain = Counter(p.domain for p in eligible)
    return prompts, {
        "attributes": list(attributes),
        "dataset": dataset.snapshot.provenance.model_dump(mode="json"),
        "dataset_fingerprint": dataset.snapshot.content_fingerprint,
        "algorithm": "domain-proportional-largest-remainder-v1",
        "selection_seed": config.selection_seed,
        "requested": limit,
        "available": len(eligible),
        "selected": len(prompts),
        "shortfall": shortfall,
        "available_by_domain": dict(sorted(available_by_domain.items())),
        "selected_by_domain": {
            domain: selected_by_domain[domain] for domain in sorted(available_by_domain)
        },
        "prompt_ids": [p.prompt_id for p in prompts],
    }


class GenerateConfig(FrozenModel):
    model: ModelConfig
    steering_profile: SteeringProfile | None = None
    prompts: Path
    output: Path
    condition: Condition
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    method: MethodConfig | None = None
    artifact: Path | None = None
    baseline: Path | None = None
    # Rendered per-prompt suffixes appended to the configured base system prompt.
    system_instructions: dict[str, str] | None = None
    attribute_system_instructions: dict[str, dict[str, str]] | None = None
    attribute_instruction_order: tuple[Identifier, ...] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_instructions(self) -> "GenerateConfig":
        order = self.attribute_instruction_order
        if order is not None:
            if self.attribute_system_instructions is None:
                raise ValueError(
                    "attribute_instruction_order requires attribute_system_instructions"
                )
            if len(order) != len(set(order)) or set(order) != set(
                self.attribute_system_instructions
            ):
                raise ValueError(
                    "attribute_instruction_order must uniquely match the instruction attributes"
                )
        if self.method is not None and self.artifact is None:
            raise ValueError("steered generation requires a fitted artifact")
        return self


def generation_worker(
    model: ModelConfig,
    generation: GenerationConfig,
    *,
    steering_profile: SteeringProfile | None = None,
    method: MethodConfig | None = None,
    max_attributes: int = 1,
) -> ModelWorker:
    """One persistent vLLM engine for any number of generation stages.

    With a method, every site of its profile site set is hooked once; unsteered stages
    on the same worker leave all of them as pass-throughs.
    """
    plan = None
    if method is not None:
        plan = steering_plan(steering_profile, method, max_attributes=max_attributes)
    return ModelWorker(
        model=model.model_dump(mode="json"),
        engine=generation.vllm,
        seed=generation.seed,
        plan=plan,
        method=method.model_dump(mode="json") if method is not None else None,
    )


def run_generation(worker: ModelWorker, config: GenerateConfig, log_path: Path) -> Path:
    """Write the exact stage config and have the worker generate it."""
    with tempfile.TemporaryDirectory(prefix="multisteer-generation-") as temporary:
        path = Path(temporary) / "generation.yaml"
        path.write_text(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False))
        worker.generate(path, log_path)
    return config.output / "responses.json"


@hydra.main(version_base=None, config_path=None, config_name=None)
def main(cfg: DictConfig) -> None:
    """Generate the exact saved prompt panel; optionally include baseline responses."""
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    config = GenerateConfig.model_validate(resolved)
    if config.output.exists():
        raise FileExistsError(f"generation output already exists: {config.output}")
    worker = generation_worker(
        config.model,
        config.generation,
        steering_profile=config.steering_profile,
        method=config.method,
        max_attributes=max(1, len(config.condition.targeted_attributes)),
    )
    try:
        run_generation(worker, config, config.output.with_suffix(".log"))
    finally:
        worker.close()
    LOGGER.info("Saved responses to %s", config.output / "responses.json")


if __name__ == "__main__":
    main()
