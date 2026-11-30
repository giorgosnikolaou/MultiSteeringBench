"""Run generative utility benchmarks on a calibration study's selected operating point.

Three conditions answer the same questions on one vLLM worker:
- ``unsteered``: the model with its system prompt only;
- ``steered``: the study's chosen trial (``best.json`` or ``trial=N``);
- ``prompted``: the study's attributes requested as positive instructions, no steering.

    uv run --extra evaluation python -m multisteer.utility_benchmarks \
        study=artifacts/calibration/<study> output=artifacts/utility/<study>
    uv run --extra evaluation python -m multisteer.utility_benchmarks \
        'studies=[<study>,<study>]' output=artifacts/utility/<run>

Responses are cached by their exact generation identity, so unsteered and prompted runs
are generated once and reused by later studies with the same model, worker and questions.
"""

import fcntl
import json
import logging
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any, Literal

import hydra
from omegaconf import DictConfig, OmegaConf
from pydantic import Field, model_validator

from multisteer.core import FrozenModel
from multisteer.data.datasets.models import AffordanceRecord
from multisteer.data.datasets.training import AttributeDefinition
from multisteer.evaluation.models import Condition, EvaluationInput, ResponseRecord
from multisteer.evaluation.utility.benchmarks import BENCHMARK_TASKS, Generate, run_benchmark
from multisteer.extract_activations import ModelConfig
from multisteer.generation import (
    GenerateConfig,
    GenerationConfig,
    generation_worker,
    run_generation,
)
from multisteer.hashing import canonical_json, sha256_text
from multisteer.methods.registry import MethodConfig
from multisteer.model.client import ModelWorker, steering_plan
from multisteer.prompting import positive_instructions_for_any_prompt
from multisteer.steering.profile import SteeringProfile

LOGGER = logging.getLogger(__name__)

type ConditionId = Literal["unsteered", "steered", "prompted"]


class UtilityBenchmarkConfig(FrozenModel):
    # One study writes to ``output``; a list writes each study to ``output/<study name>``,
    # sharing one vLLM worker among studies whose steering plans are identical.
    study: Path | None = None
    studies: tuple[Path, ...] = ()
    output: Path
    # A validated trial number from candidates.json; null selects best.json.
    trial: int | None = None
    benchmarks: tuple[str, ...] = ("gsm8k_platinum",)
    conditions: tuple[ConditionId, ...] = ("unsteered", "steered", "prompted")
    # Number of questions in a seeded random subset; null scores every question.
    limit: int | None = Field(default=None, gt=0)
    subset_seed: int = 8
    instruction_seed: int = 8
    # Deep-merged onto the study's generation config (e.g. args.max_new_tokens).
    generation: dict[str, Any] = Field(default_factory=dict)
    response_cache: Path | None = None
    bootstrap_samples: int = Field(default=2000, ge=0)
    # "study" keeps the study's decoding (calibration is greedy); "recommended" samples with
    # the selected model config's recommended_decoding (model=<preset>).
    decoding: Literal["study", "recommended"] = "study"
    model: ModelConfig | None = None

    @model_validator(mode="after")
    def valid_selection(self) -> "UtilityBenchmarkConfig":
        unknown = set(self.benchmarks) - BENCHMARK_TASKS.keys()
        if unknown or not self.benchmarks:
            raise ValueError(f"benchmarks must be chosen from {sorted(BENCHMARK_TASKS)}")
        if "unsteered" not in self.conditions or len(set(self.conditions)) != len(self.conditions):
            raise ValueError("conditions must be unique and include unsteered")
        if (self.study is None) == (not self.studies):
            raise ValueError("choose either study or studies")
        if self.studies and self.trial is not None:
            raise ValueError("trial selects one study's candidate; use it with study")
        if self.decoding == "recommended" and self.model is None:
            raise ValueError("decoding=recommended needs the model's config: pass model=<preset>")
        return self


class StudySelection(FrozenModel):
    """Everything needed to regenerate one trial of a finished calibration study."""

    study: Path
    trial: int
    model: ModelConfig
    steering_profile: SteeringProfile | None
    worker_method: MethodConfig
    method: MethodConfig
    artifact: Path
    attributes: dict[str, AttributeDefinition]
    generation: GenerationConfig

    def worker_identity(self) -> str:
        """Studies with equal identities can share one worker with identical behavior.

        It covers the model, engine and decoding settings, and the hooked steering plan
        (sites, operation and buffer capacities), which is what a worker fixes at startup.
        """
        plan = steering_plan(
            self.steering_profile, self.worker_method, max_attributes=len(self.attributes)
        )
        return sha256_text(
            canonical_json(
                {
                    "model": self.model.model_dump(mode="json"),
                    "generation": self.generation.model_dump(mode="json"),
                    "plan": asdict(plan),
                }
            )
        )

    def reference_identity(self) -> str:
        """Unsteered and prompted responses come from the unmodified model on a worker with no
        steering hooks: switched-off hooks still change bf16 rounding, which flipped 4-7% of
        greedy GSM8K answers between method workers. These responses depend only on the
        model and its decoding, so every method and case shares them.
        """
        return sha256_text(
            canonical_json(
                {
                    "model": self.model.model_dump(mode="json"),
                    "generation": self.generation.model_dump(mode="json"),
                    "plan": None,
                }
            )
        )

    def worker_group(self) -> str:
        """Studies that can share a started worker: the same behavior and the same method.

        Methods with equal plans (CAA, Spillover-CAA, LAT) still need their own worker,
        because a worker loads fitted artifacts with its own method class.
        """
        method = self.worker_method.model_dump(mode="json", exclude={"request"})
        return sha256_text(canonical_json({"worker": self.worker_identity(), "method": method}))


def _merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def model_id(model: ModelConfig | dict[str, Any]) -> str:
    args = model.model_args if isinstance(model, ModelConfig) else model["model_args"]
    return args["pretrained_model_name_or_path"]


def decoding_overrides(decoding: str, model: ModelConfig | None) -> dict[str, Any]:
    """Generation overrides that switch a study to its model's recommended sampling."""
    if decoding == "study":
        return {}
    if model is None or not model.recommended_decoding:
        name = model_id(model) if model is not None else "the model"
        raise ValueError(f"no recommended_decoding for {name}; add it to its configs/model/ preset")
    return {"args": {"do_sample": True, **model.recommended_decoding}}


def load_study(
    study: Path,
    trial: int | None = None,
    generation: dict[str, Any] | None = None,
    *,
    decoding: str = "study",
    model: ModelConfig | None = None,
) -> StudySelection:
    """Load a study's selected trial; ``model`` (the selected preset) supplies the sampling.

    The weights still load from the study's saved model config, which pins the revision used
    in calibration; only ``recommended_decoding`` comes from ``model``, whose ID must match.
    """
    config = json.loads((study / "config.json").read_text(encoding="utf-8"))
    if model is not None and model_id(model) != model_id(config["model"]):
        raise ValueError(
            f"{study.name} uses {model_id(config['model'])}, not the selected {model_id(model)}"
        )
    sampling = decoding_overrides(decoding, model)
    if trial is None:
        chosen = json.loads((study / "best.json").read_text(encoding="utf-8"))
    else:
        candidates = json.loads((study / "candidates.json").read_text(encoding="utf-8"))
        matches = [candidate for candidate in candidates if candidate["trial"] == trial]
        if len(matches) != 1:
            raise ValueError(f"trial {trial} is not a candidate of {study}")
        chosen = matches[0]
    artifact = Path(chosen["fit_path"])
    if not artifact.is_dir():
        raise FileNotFoundError(f"fitted artifact is missing: {artifact}")
    return StudySelection(
        study=study.resolve(),
        trial=int(chosen["trial"]),
        model=ModelConfig.model_validate(config["model"]),
        steering_profile=(
            SteeringProfile.model_validate(config["steering_profile"])
            if config.get("steering_profile")
            else None
        ),
        worker_method=MethodConfig.model_validate(config["method"]),
        method=MethodConfig.model_validate(chosen["method"]),
        artifact=artifact,
        attributes={
            name: AttributeDefinition.model_validate(entry)
            for name, entry in config["attributes"].items()
        },
        generation=GenerationConfig.model_validate(
            _merge(_merge(config["generation"], generation or {}), sampling)
        ),
    )


REFERENCE_CONDITIONS: tuple[ConditionId, ...] = ("unsteered", "prompted")


@contextmanager
def _cache_lock(entry: Path) -> Iterator[None]:
    """Let one process generate a cache entry while others sharing the cache wait for it."""
    entry.mkdir(parents=True, exist_ok=True)
    with (entry / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


class ConditionGenerator:
    """Generate one condition through a worker, with an identity-keyed cache.

    Reference conditions (unsteered, prompted) are generated only on a plain worker; with
    ``worker=None`` they must already be cached.
    """

    def __init__(
        self,
        selection: StudySelection,
        condition: ConditionId,
        worker: ModelWorker | None,
        *,
        instruction_seed: int,
        log_path: Path,
        cache: Path | None,
    ) -> None:
        self.selection, self.condition = selection, condition
        self.worker, self.instruction_seed = worker, instruction_seed
        self.log_path, self.cache = log_path, cache
        self.cache_key: str | None = None

    def stage(self, prompts: Sequence[AffordanceRecord], root: Path) -> GenerateConfig:
        selection = self.selection
        attributes = tuple(selection.attributes)
        common = {
            "model": selection.model,
            "prompts": root / "prompts.json",
            "output": root / self.condition,
            "generation": selection.generation,
        }
        if self.condition == "unsteered":
            return GenerateConfig(condition=Condition(id="unsteered"), **common)
        if self.condition == "steered":
            return GenerateConfig(
                condition=Condition(id="steered", targeted_attributes=attributes),
                method=selection.method,
                artifact=selection.artifact,
                **common,
            )
        return GenerateConfig(
            condition=Condition(
                id="prompted",
                targeted_attributes=attributes,
                metadata={
                    "control": "positive_instruction",
                    "instruction_seed": self.instruction_seed,
                },
            ),
            attribute_system_instructions=positive_instructions_for_any_prompt(
                tuple(selection.attributes.values()), prompts, seed=self.instruction_seed
            ),
            attribute_instruction_order=attributes,
            **common,
        )

    def identity(self, stage: GenerateConfig, prompts: Sequence[AffordanceRecord]) -> str:
        settings = stage.model_dump(mode="json", exclude={"prompts", "output", "metadata"})
        return sha256_text(
            canonical_json(
                {
                    "stage": settings,
                    "prompts": [prompt.model_dump(mode="json") for prompt in prompts],
                    "worker": (
                        self.selection.reference_identity()
                        if self.condition in REFERENCE_CONDITIONS
                        else self.selection.worker_identity()
                    ),
                }
            )
        )

    def __call__(self, prompts: Sequence[AffordanceRecord]) -> list[ResponseRecord]:
        with tempfile.TemporaryDirectory(prefix="multisteer-utility-") as temporary:
            root = Path(temporary)
            stage = self.stage(prompts, root)
            self.cache_key = self.identity(stage, prompts)
            cached = self.cache / self.cache_key / "responses.json" if self.cache else None
            # Jobs sharing the cache would otherwise generate the same reference concurrently.
            can_generate = cached is not None and self.worker is not None
            with _cache_lock(cached.parent) if can_generate else nullcontext():
                if cached is not None and cached.exists():
                    LOGGER.info(
                        "Reusing cached %s responses %s", self.condition, self.cache_key[:12]
                    )
                    path = cached
                elif self.worker is None:
                    raise RuntimeError(
                        f"{self.condition} responses must come from the plain reference worker"
                    )
                else:
                    (root / "prompts.json").write_text(
                        json.dumps([prompt.model_dump(mode="json") for prompt in prompts]),
                        encoding="utf-8",
                    )
                    LOGGER.info(
                        "Generating %s responses: %d questions", self.condition, len(prompts)
                    )
                    path = run_generation(self.worker, stage, self.log_path)
                    if cached is not None:
                        partial = cached.with_suffix(".partial")
                        shutil.copyfile(path, partial)
                        partial.replace(cached)
                data = EvaluationInput.model_validate_json(path.read_text(encoding="utf-8"))
        return list(data.responses)


def _accuracies(report: dict[str, Any]) -> dict[str, dict[str, float]]:
    return {
        name: {condition: values["accuracy"] for condition, values in summary["conditions"].items()}
        for name, summary in report["benchmarks"].items()
    }


def run(config: UtilityBenchmarkConfig) -> dict[str, Any]:
    """Generate references once on a plain worker, then each study's steered responses."""
    load = partial(
        load_study,
        generation=config.generation,
        decoding=config.decoding,
        model=config.model,
    )
    if config.study is not None:
        if config.output.exists() and any(config.output.iterdir()):
            raise FileExistsError(f"utility output already exists: {config.output}")
        studies = [(load(config.study, config.trial), config.output)]
    else:
        studies = [(load(study, None), config.output / study.name) for study in config.studies]
    pending = []
    for selection, output in studies:
        if (output / "summary.json").exists():
            LOGGER.info("Skipping finished study %s", selection.study.name)
            continue
        if output.exists():
            shutil.rmtree(output)  # an interrupted study; cached responses are reused
        pending.append((selection, output))

    # Phase 1: unsteered and prompted responses from the unmodified model, once per model and
    # question set. A worker process starts only if something is missing from the cache.
    references = tuple(c for c in config.conditions if c in REFERENCE_CONDITIONS)
    by_reference: dict[str, list[StudySelection]] = {}
    for selection, _ in pending:
        by_reference.setdefault(selection.reference_identity(), []).append(selection)
    for members in by_reference.values():
        worker = _worker(members[0], plain=True)
        try:
            for selection in members:
                for benchmark in config.benchmarks:
                    _run_benchmark(
                        selection, benchmark, config, dict.fromkeys(references, worker), None
                    )
        finally:
            worker.close()

    # Phase 2: steered responses on method workers; references come from the cache.
    groups: dict[str, list[tuple[StudySelection, Path]]] = {}
    for selection, output in pending:
        groups.setdefault(selection.worker_group(), []).append((selection, output))
    results: dict[str, Any] = {}
    for members in groups.values():
        worker = _worker(members[0][0], plain=False)
        try:
            for selection, output in members:
                LOGGER.info("Study %s", selection.study.name)
                results[selection.study.name] = _accuracies(
                    run_study(selection, worker, config, output)
                )
        finally:
            worker.close()
    return results


def _worker(selection: StudySelection, *, plain: bool) -> ModelWorker:
    """A worker process starts on its first request, so an unused worker costs nothing."""
    return generation_worker(
        selection.model,
        selection.generation,
        steering_profile=selection.steering_profile,
        method=None if plain else selection.worker_method,
        max_attributes=len(selection.attributes),
    )


def _run_benchmark(
    selection: StudySelection,
    benchmark: str,
    config: UtilityBenchmarkConfig,
    workers: dict[ConditionId, ModelWorker | None],
    directory: Path | None,
) -> tuple[Any, dict[ConditionId, ConditionGenerator]]:
    if config.response_cache is None:
        raise ValueError("response_cache is required: references are shared through it")
    generators = {
        condition: ConditionGenerator(
            selection,
            condition,
            worker,
            instruction_seed=config.instruction_seed,
            log_path=(directory or config.output) / f"{condition}.generation.log",
            cache=config.response_cache,
        )
        for condition, worker in workers.items()
    }
    conditions: dict[str, Generate] = dict(generators)
    result = run_benchmark(
        benchmark,
        conditions,
        baseline_id="unsteered",
        reference_ids=("prompted",) if "prompted" in conditions else (),
        samples_per_prompt=selection.generation.samples_per_prompt,
        limit=config.limit,
        subset_seed=config.subset_seed,
        seed=selection.generation.seed,
        bootstrap_samples=config.bootstrap_samples,
    )
    return result, generators


def run_study(
    selection: StudySelection,
    worker: ModelWorker,
    config: UtilityBenchmarkConfig,
    output: Path,
) -> dict[str, Any]:
    """Run every benchmark for one study: steered on its method worker, references cached."""
    output.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "study": str(selection.study),
        "trial": selection.trial,
        "attributes": list(selection.attributes),
        "method": selection.method.model_dump(mode="json"),
        "artifact": str(selection.artifact),
        "model": selection.model.model_dump(mode="json"),
        "generation": selection.generation.model_dump(mode="json"),
        "worker_identity": selection.worker_identity(),
        "reference_identity": selection.reference_identity(),
        "config": config.model_dump(mode="json"),
        "benchmarks": {},
    }
    for benchmark in config.benchmarks:
        directory = output / benchmark
        directory.mkdir()
        workers = {
            condition: None if condition in REFERENCE_CONDITIONS else worker
            for condition in config.conditions
        }
        result, generators = _run_benchmark(selection, benchmark, config, workers, directory)
        with (directory / "samples.jsonl").open("w", encoding="utf-8") as handle:
            for row in result.samples:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        for condition, records in result.responses.items():
            data = EvaluationInput(
                conditions=(Condition(id=condition),),
                responses=tuple(records),
                metadata={"benchmark": benchmark, "task": result.task},
            )
            (directory / f"{condition}.responses.json").write_text(
                data.model_dump_json(indent=2), encoding="utf-8"
            )
        report["benchmarks"][benchmark] = {
            "task": result.task,
            "doc_ids": list(result.doc_ids),
            "response_cache_keys": {
                condition: generator.cache_key for condition, generator in generators.items()
            },
            **result.summary,
        }
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


@hydra.main(version_base=None, config_path="../configs", config_name="utility_benchmarks")
def main(cfg: DictConfig) -> None:
    raw = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    print(json.dumps(run(UtilityBenchmarkConfig.model_validate(raw)), indent=2))


if __name__ == "__main__":
    main()
