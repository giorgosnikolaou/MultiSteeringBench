"""Ensure independently extracted attribute activations exist in a shared bank."""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from typing import Any, Literal

import hydra
from omegaconf import DictConfig, OmegaConf
from pydantic import Field, model_validator

from multisteer.activations import ActivationDataset, ActivationSite
from multisteer.activations.bank import ActivationBank, ActivationRequest
from multisteer.activations.collector import CONTRAST_RENDERING_PROTOCOL, write_rendered_prompts
from multisteer.activations.identity import prepare_model
from multisteer.core import FrozenModel
from multisteer.data.datasets.registry import DataConfig, load_data
from multisteer.data.datasets.training import AttributeDataset, ContrastiveDataset
from multisteer.data.datasets.training.base import AttributeDefinition
from multisteer.hashing import canonical_json, sha256_text
from multisteer.model.client import ModelWorker, VLLMEngineConfig, capture_plan, vllm_versions
from multisteer.steering.profile import SteeringProfile

LOGGER = logging.getLogger(__name__)


class TemplateConfig(FrozenModel):
    system_prompt: str
    # Extra variables consumed by a tokenizer's Jinja chat template. Qwen3 uses
    # ``enable_thinking`` here; keeping these separate from tokenizer loading
    # options makes the rendered-prompt protocol explicit and auditable.
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(FrozenModel):
    model_args: dict[str, Any]
    tokenizer_args: dict[str, Any]
    template_args: TemplateConfig
    sites: tuple[ActivationSite, ...] = ()
    # The developer's recommended sampling, used by evaluations that sample. It describes the
    # model rather than identifying it, so it is excluded from every dump: saved configs and the
    # fingerprints and cache keys built from them stay as they were before it existed.
    recommended_decoding: dict[str, Any] = Field(default_factory=dict, exclude=True)
    # vLLM engine settings a model needs, read by the generation config's interpolations (for
    # example a larger GPU memory share). Excluded from dumps for the same reason.
    vllm: dict[str, Any] = Field(default_factory=dict, exclude=True)


class CatalogConfig(FrozenModel):
    attributes: dict[str, AttributeDefinition] = Field(min_length=1)
    incompatible_attribute_pairs: tuple[tuple[str, str], ...] = ()

    @model_validator(mode="before")
    @classmethod
    def add_ids(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and isinstance(value.get("attributes"), Mapping):
            return {
                **value,
                "attributes": {
                    key: {"id": key, **item} if isinstance(item, Mapping) else item
                    for key, item in value["attributes"].items()
                },
            }
        return value


class CaptureConfig(FrozenModel):
    contrastive_seed: int = 8
    # Contrastive pairs per engine call; both branches of each pair run in that call.
    batch_size: int = Field(default=128, gt=0)
    sites: tuple[ActivationSite, ...] = Field(min_length=1)
    # "last" keeps the final token of the forwarded sequence: the last prompt token, or
    # with response_tokens the last generated token before EOS. "all" keeps every token.
    positions: Literal["last", "all"] = "last"
    response_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def valid_capture(self) -> CaptureConfig:
        if len({site.id for site in self.sites}) != len(self.sites):
            raise ValueError("activation site IDs must be unique")
        return self


class BankConfig(FrozenModel):
    root: Path
    shard_size: int = Field(default=1024, gt=0)
    save_rendered_prompts: bool = False


class ActivationExtractionConfig(FrozenModel):
    """Typed sections mirror the composed YAML, including the model's system prompt."""

    model: ModelConfig
    steering_profile: SteeringProfile
    data: DataConfig
    catalog: CatalogConfig
    activation: CaptureConfig
    bank: BankConfig
    vllm: VLLMEngineConfig = Field(
        default_factory=lambda: VLLMEngineConfig(gpu_memory_utilization=0.85, max_num_seqs=256)
    )
    attribute_ids: Literal["all"] | tuple[str, ...] = "all"
    report_output: Path | None = None

    @model_validator(mode="after")
    def validate_selection(self) -> ActivationExtractionConfig:
        self.steering_profile.validate_model(self.model.model_args)
        if self.attribute_ids != "all":
            if not self.attribute_ids or len(set(self.attribute_ids)) != len(self.attribute_ids):
                raise ValueError("attribute_ids must be a nonempty list of unique IDs, or 'all'")
            if unknown := set(self.attribute_ids) - self.catalog.attributes.keys():
                raise ValueError(f"unknown attributes: {sorted(unknown)}")
        return self


def _attribute_identity(attribute: AttributeDefinition) -> dict[str, Any]:
    result = attribute.model_dump(mode="json", exclude={"description", "evaluation", "calibration"})
    # Unrestricted domains preserve the identities of existing bank entries.
    result["prompt_compatibility"] = {
        key: sorted(value)
        for key, value in result["prompt_compatibility"].items()
        if key != "domains" or value
    }
    return result


def run_extraction(config: ActivationExtractionConfig) -> dict[str, ActivationDataset]:
    """Validate input, resolve identities, and lazily extract missing attributes."""
    snapshot = load_data(config.data)
    source = AttributeDataset(snapshot=snapshot, **config.catalog.model_dump())
    selected = source.attribute_ids if config.attribute_ids == "all" else config.attribute_ids
    contrastive = ContrastiveDataset(source, seed=config.activation.contrastive_seed)
    pair_sets = {
        attribute: tuple(contrastive.pairs_for(attribute)) for attribute in sorted(selected)
    }
    if starved := [attribute for attribute, pairs in pair_sets.items() if not pairs]:
        raise ValueError(f"no compatible prompts for attributes: {starved}")
    capture = config.activation
    prepared = prepare_model(
        config.model.model_args,
        config.model.tokenizer_args,
        response_tokens=capture.response_tokens,
    )
    system_prompt = config.model.template_args.system_prompt
    chat_template_kwargs = config.model.template_args.chat_template_kwargs
    common = {
        **prepared.identity,
        "runtime": {
            "backend": "vllm",
            "packages": vllm_versions(config.vllm),
            "engine": {**config.vllm.numerics, "enforce_eager": True},
            "pairs_per_call": capture.batch_size,
        },
        "dataset_fingerprint": snapshot.content_fingerprint,
        "system_prompt": system_prompt,
        "chat_template_kwargs": chat_template_kwargs,
        "contrast_rendering": CONTRAST_RENDERING_PROTOCOL,
        "capture": {
            "sites": [
                site.model_dump(mode="json") for site in sorted(capture.sites, key=lambda s: s.id)
            ],
            "positions": capture.positions,
            "response_tokens": capture.response_tokens,
        },
        "contrastive_seed": capture.contrastive_seed,
    }
    requests = [
        ActivationRequest(
            attribute_id=attribute,
            pairs=pairs,
            identity={
                **common,
                "attribute": _attribute_identity(source.attributes[attribute]),
                "pairs_fingerprint": sha256_text(
                    canonical_json([pair.model_dump(mode="json") for pair in pairs])
                ),
            },
        )
        for attribute, pairs in pair_sets.items()
    ]
    bank = ActivationBank(config.bank.root)
    # Preflight every existing entry before allocating model weights.
    for request in requests:
        hit = bank.lookup(request)
        LOGGER.info(
            "%s: %s (%d pairs)",
            request.attribute_id,
            "reusable" if hit is not None else "missing",
            len(request.pairs),
        )
    outputs = {}
    entries = []
    with ExitStack() as stack:
        worker: ModelWorker | None = None
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="multisteer-bank-")))
        log_path = config.bank.root / "_runs" / "extraction-worker.log"
        for request in requests:

            def build(path: Path, request: ActivationRequest = request) -> ActivationDataset:
                nonlocal worker
                if worker is None:
                    LOGGER.info("Starting the vLLM capture worker for missing bank entries")
                    worker = stack.enter_context(
                        ModelWorker(
                            model={
                                **config.model.model_dump(mode="json"),
                                "model_args": prepared.model_args,
                                "tokenizer_args": prepared.tokenizer_args,
                            },
                            engine=config.vllm,
                            seed=capture.contrastive_seed,
                            plan=capture_plan(
                                config.steering_profile, capture.sites, positions=capture.positions
                            ),
                        )
                    )
                pairs_path = scratch / f"{request.fingerprint}.pairs.json"
                pairs_path.write_text(
                    json.dumps([pair.model_dump(mode="json") for pair in request.pairs])
                )
                command = scratch / f"{request.fingerprint}.collect.json"
                command.write_text(
                    json.dumps(
                        {
                            "pairs": str(pairs_path),
                            "output": str(path),
                            "system_prompt": system_prompt,
                            "response_tokens": capture.response_tokens,
                            "batch_size": capture.batch_size,
                            "shard_size": config.bank.shard_size,
                            "model_id": str(
                                config.model.model_args["pretrained_model_name_or_path"]
                            ),
                            "dataset_fingerprint": contrastive.source.snapshot.content_fingerprint,
                            "attribute_id": request.attribute_id,
                            "provenance": contrastive.source.snapshot.provenance.model_dump(
                                mode="json"
                            ),
                            "identity": request.identity,
                            "contrastive_seed": contrastive.seed,
                            "sites": [site.model_dump(mode="json") for site in capture.sites],
                        }
                    )
                )
                worker.request("collect", command, log_path)
                return ActivationDataset(path)

            def diagnostics(path: Path, request: ActivationRequest = request) -> None:
                if not config.bank.save_rendered_prompts:
                    return
                target = path / "rendered-prompts.jsonl"
                if target.exists():
                    return
                temporary = path / ".rendered-prompts.jsonl.tmp"
                with temporary.open("w", encoding="utf-8") as sink:
                    for batch in batched(request.pairs, capture.batch_size):
                        write_rendered_prompts(
                            sink,
                            batch,
                            prepared.tokenizer,
                            system_prompt,
                            chat_template_kwargs=chat_template_kwargs,
                        )
                temporary.replace(target)

            result = bank.ensure(request, build, diagnostics=diagnostics)
            outputs[request.attribute_id] = result.dataset
            entries.append(
                {
                    "attribute_id": request.attribute_id,
                    "fingerprint": request.fingerprint,
                    "path": str(result.dataset.root.resolve()),
                    "status": result.status,
                    "record_count": len(result.dataset),
                }
            )
            LOGGER.info("%s: %s at %s", request.attribute_id, result.status, result.dataset.root)
    report = bank.write_run_report(
        {
            "source": snapshot.provenance.model_dump(mode="json"),
            "dataset_fingerprint": snapshot.content_fingerprint,
            "batch_size": capture.batch_size,
            "shard_size": config.bank.shard_size,
            "entries": entries,
        },
        output=config.report_output,
    )
    LOGGER.info("Activation bank report: %s", report)
    return outputs


@hydra.main(version_base=None, config_path="../configs", config_name="extract_activations")
def main(cfg: DictConfig) -> None:
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    run_extraction(ActivationExtractionConfig.model_validate(resolved))


if __name__ == "__main__":
    main()
