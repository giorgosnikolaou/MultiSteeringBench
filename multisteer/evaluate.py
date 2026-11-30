"""Execute a configured evaluation suite and persist its resolved inputs and results."""

import json
import logging
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import cache, partial
from hashlib import file_digest
from pathlib import Path
from typing import Any, Self, cast

import hydra
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from pydantic import Field, model_validator

from multisteer.core import FrozenModel, Identifier
from multisteer.data.datasets.registry import DataConfig, load_data
from multisteer.data.datasets.training import AttributeDataset, AttributeDefinition
from multisteer.evaluation.aggregate import summarize
from multisteer.evaluation.base import (
    ClientFactory,
    EvaluationContext,
    LanguageFactory,
    PreparedMetric,
    ResponseMetric,
)
from multisteer.evaluation.deterministic.language import LanguageIdentifier
from multisteer.evaluation.models import (
    Condition,
    EvaluationConfig,
    EvaluationInput,
    EvaluationReport,
    MetricConfig,
    MetricOutput,
    MetricResult,
    MetricScore,
    ResponseKey,
    ResponseRecord,
)
from multisteer.evaluation.registry import METRICS, create_metric
from multisteer.extract_activations import CatalogConfig, ModelConfig
from multisteer.generation import (
    GenerateConfig,
    GenerationConfig,
    generation_worker,
    resolve_attributes,
    resolve_continuation_policy,
    run_generation,
    select_prompts,
)
from multisteer.hashing import canonical_json, sha256_text
from multisteer.llm import ResponseCache, StructuredLLMClient, structured_client
from multisteer.methods.registry import MethodConfig, create_method
from multisteer.prompting import materialize_positive_instructions
from multisteer.steering.profile import SteeringProfile

LOGGER = logging.getLogger(__name__)


class RuntimeConfig(FrozenModel):
    model: ModelConfig
    steering_profile: SteeringProfile | None = None
    method: MethodConfig | None = None
    artifact: Path | None = None
    conditions: dict[Identifier, dict[str, Any] | None] = Field(
        default_factory=lambda: {"unsteered": None}, min_length=1
    )
    # Adds a condition requesting every selected attribute as a positive instruction, with
    # no steering. Language quality is judged against it.
    prompted_condition: Identifier | None = None
    instruction_seed: int = 8

    @model_validator(mode="after")
    def steering_artifact(self) -> Self:
        if (self.method is None) != (self.artifact is None):
            raise ValueError("runtime method and artifact must be supplied together")
        if self.method is None and any(r is not None for r in self.conditions.values()):
            raise ValueError("steered conditions require a method and artifact")
        if self.prompted_condition in self.conditions:
            raise ValueError("prompted_condition must not repeat a configured condition")
        return self


class EvaluateConfig(FrozenModel):
    input: Path | None = None
    output: Path
    catalog: CatalogConfig
    evaluation: EvaluationConfig
    attributes: dict[str, AttributeDefinition] = Field(default_factory=dict)
    mast: str | None = None
    data: DataConfig | None = None
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    # Shared profile for attribute judges; utility metrics interpolate it through Hydra.
    llm_api: dict[str, Any] = Field(default_factory=dict)
    judge_cache: Path = Path("artifacts/evaluation/judge-cache")
    runtime: RuntimeConfig | None = None

    @model_validator(mode="after")
    def generation_inputs(self) -> Self:
        if self.data is not None:
            if self.input is not None:
                raise ValueError("choose saved input or a dataset for fresh generation")
            if not self.attributes or self.runtime is None:
                raise ValueError("fresh evaluation requires selected attributes and a runtime")
            if self.data.args.get("split") not in (None, "evaluation"):
                raise ValueError("fresh evaluation requires the evaluation split")
        return self


def resolve_config(config: DictConfig) -> EvaluateConfig:
    """Build the selected attributes' metrics, or the full suite for saved inputs."""
    config = resolve_attributes(config)
    raw = cast(dict[str, Any], OmegaConf.to_container(config, resolve=True, throw_on_missing=True))
    resolve_continuation_policy(raw["generation"], raw["attributes"])
    if raw["evaluation"].pop("include_attribute_metrics", False):
        catalog = CatalogConfig.model_validate(raw["catalog"])
        names = raw["attributes"] or catalog.attributes
        metrics = {}
        for name in names:
            attribute = catalog.attributes[name]
            metrics[name] = attribute.metric(raw.get("llm_api", {})).model_dump(mode="json")
        raw["evaluation"] = OmegaConf.to_container(
            OmegaConf.merge({"metrics": metrics}, raw["evaluation"])
        )
    return EvaluateConfig.model_validate(raw)


def generate_input(config: EvaluateConfig) -> EvaluationInput:
    """Generate all explicitly configured conditions on one shared panel with vLLM."""
    if config.data is None or config.runtime is None:
        raise ValueError("fresh evaluation requires data and runtime configuration")
    runtime = config.runtime
    snapshot = load_data(config.data)
    if snapshot.provenance.split not in (None, "evaluation"):
        raise ValueError("fresh evaluation requires the evaluation split")
    dataset = AttributeDataset(snapshot=snapshot, **config.catalog.model_dump())
    prompts, selection = select_prompts(dataset, tuple(config.attributes), config.generation)
    prototype = create_method(runtime.method) if runtime.method else None
    requests = {
        key: prototype.parse_request(request) if request is not None and prototype else None
        for key, request in runtime.conditions.items()
    }
    baseline = config.evaluation.baseline_id
    if baseline not in requests or requests[baseline] is not None:
        raise ValueError("generation conditions require an unsteered baseline")
    conditions = []
    for name, request in requests.items():
        targeted = request.targeted_attributes if request is not None else ()
        if set(targeted) - config.attributes.keys():
            raise ValueError(f"{name}: request targets attributes outside the selected set")
        conditions.append(
            Condition(
                id=name,
                targeted_attributes=targeted,
                metadata={"request": request.model_dump(mode="json") if request else None},
            )
        )
    instructions = None
    if runtime.prompted_condition is not None:
        instructions = materialize_positive_instructions(
            dataset, prompts, tuple(config.attributes), seed=runtime.instruction_seed
        )
        conditions.append(
            Condition(
                id=runtime.prompted_condition,
                targeted_attributes=tuple(config.attributes),
                metadata={
                    "control": "positive_instruction",
                    "instruction_seed": runtime.instruction_seed,
                },
            )
        )
    responses: list[ResponseRecord] = []
    with tempfile.TemporaryDirectory(prefix="multisteer-evaluate-") as temporary:
        root = Path(temporary)
        (root / "prompts.json").write_text(
            json.dumps([prompt.model_dump(mode="json") for prompt in prompts]), encoding="utf-8"
        )
        worker = generation_worker(
            runtime.model,
            config.generation,
            steering_profile=runtime.steering_profile,
            method=runtime.method,
            max_attributes=len(config.attributes),
        )
        try:
            for condition in conditions:
                prompted = condition.id == runtime.prompted_condition
                request = None if prompted else runtime.conditions[condition.id]
                stage = GenerateConfig(
                    model=runtime.model,
                    steering_profile=runtime.steering_profile,
                    prompts=root / "prompts.json",
                    output=root / condition.id,
                    condition=condition,
                    generation=config.generation,
                    method=(
                        runtime.method.model_copy(update={"request": request})
                        if request is not None and runtime.method is not None
                        else None
                    ),
                    artifact=runtime.artifact if request is not None else None,
                    attribute_system_instructions=instructions if prompted else None,
                    attribute_instruction_order=tuple(config.attributes) if prompted else None,
                )
                output = run_generation(worker, stage, config.output.with_suffix(".generation.log"))
                responses.extend(
                    EvaluationInput.model_validate_json(
                        output.read_text(encoding="utf-8")
                    ).responses
                )
        finally:
            worker.close()
    digests = {}
    if runtime.artifact is not None:
        for path in sorted(runtime.artifact.rglob("*")):
            if path.is_file():
                with path.open("rb") as source:
                    digests[str(path.relative_to(runtime.artifact))] = file_digest(
                        source, "sha256"
                    ).hexdigest()
    return EvaluationInput(
        conditions=tuple(conditions),
        responses=tuple(responses),
        metadata={
            "mast": config.mast,
            "selection": selection,
            "generation": config.generation.model_dump(mode="json"),
            "runtime": {
                "backend": "vllm",
                "method_artifact": str(runtime.artifact.resolve()) if runtime.artifact else None,
                "runtime_config": runtime.model_dump(mode="json"),
                "method_files_sha256": digests,
            },
        },
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    # Native harness artifacts include NumPy scalars/arrays.
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def write_report(
    config: EvaluateConfig,
    report: EvaluationReport,
    *,
    data: EvaluationInput | None = None,
) -> dict[str, str | int]:
    """Persist an existing report without scoring it again."""
    if config.output.exists():
        raise FileExistsError(f"evaluation output already exists: {config.output}")
    artifacts = {
        "manifest.json": {
            "protocol_version": 2,
            "config": config.model_copy(update={"evaluation": report.resolved_config}).model_dump(
                mode="json"
            ),
            "metric_metadata": {name: output.metadata for name, output in report.outputs.items()},
            "judge_statistics": report.judge_statistics,
        },
        "summary.json": report.summary,
        "report.json": report.model_dump(),
        "outputs.json": {name: output.model_dump() for name, output in report.outputs.items()},
    }
    if data is not None:
        artifacts["input.json"] = data.model_dump(mode="json")
    # Serialize first so serialization failures leave no partial run.
    serialized = {
        name: json.dumps(
            value, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default
        )
        + "\n"
        for name, value in artifacts.items()
    }
    serialized["metrics.jsonl"] = "".join(row.model_dump_json() + "\n" for row in report.records)
    config.output.mkdir(parents=True, exist_ok=False)
    for name, text in serialized.items():
        (config.output / name).write_text(text, encoding="utf-8")
    return {
        "output": str(config.output),
        "metrics": len(report.records),
        "metric_instances": len(report.outputs),
    }


def _reference(entry: MetricConfig, config: EvaluationConfig) -> str:
    """The condition a pairwise metric compares each response with."""
    return entry.args.get("reference") or config.baseline_id


def run_evaluation(
    data: EvaluationInput | None,
    attributes: Mapping[str, AttributeDefinition],
    config: EvaluationConfig,
    *,
    judge_cache: str | Path = "artifacts/evaluation/judge-cache",
    client_factory: ClientFactory | None = None,
    language_factory: LanguageFactory = LanguageIdentifier,
) -> EvaluationReport:
    """Factories run before scoring. Inject an existing client through client_factory."""
    entries = {
        name: entry.model_copy(update={"args": METRICS.validate(entry.handler, entry.args)})
        for name, entry in config.metrics.items()
    }
    resolved = config.model_copy(update={"metrics": entries})
    kinds = {name: METRICS.definition(entry.handler).kind for name, entry in entries.items()}
    conditions = {c.id: c for c in data.conditions} if data else {}
    if config.baseline_id in conditions and conditions[config.baseline_id].targeted_attributes:
        raise ValueError("the unsteered baseline cannot target attributes")
    if any(set(c.targeted_attributes) - attributes.keys() for c in conditions.values()):
        raise ValueError("targeted attributes missing from catalog")
    for name, entry in entries.items():
        if entry.attribute and entry.attribute not in attributes:
            raise ValueError(f"{name}: attribute missing from catalog: {entry.attribute}")
        if data is None:
            raise ValueError(f"{name}: saved responses are required")
        if kinds[name] == "pairwise" and _reference(entry, config) not in conditions:
            raise ValueError(
                f"{name}: reference condition {_reference(entry, config)!r} is missing"
                + (
                    "; fresh evaluation generates it with runtime.prompted_condition"
                    if entry.args.get("reference")
                    else ""
                )
            )

    by_condition: dict[str, dict[ResponseKey, ResponseRecord]] = defaultdict(dict)
    for record in data.responses if data else ():
        by_condition[record.condition_id][record.key] = record
    baselines = by_condition.get(config.baseline_id, {})
    clients: dict[str, StructuredLLMClient] = {}
    outputs: dict[str, MetricOutput] = {}
    summary: list[dict[str, Any]] = []
    with ExitStack() as stack:

        @cache
        def response_cache() -> ResponseCache:
            result = ResponseCache(Path(judge_cache))
            stack.callback(result.close)
            return result

        def client(profile: Mapping[str, Any]) -> StructuredLLMClient:
            key = sha256_text(canonical_json(profile))
            if key not in clients:
                if client_factory is None:
                    load_dotenv()
                    clients[key] = structured_client(profile, response_cache(), role="evaluation")
                    # Close its HTTP connections now; an in-process caller outlives the run.
                    stack.callback(clients[key].openai_client.close)
                else:
                    clients[key] = client_factory(profile)
            return clients[key]

        language_model = cache(language_factory)
        prepared: dict[str, PreparedMetric] = {}
        for name, entry in entries.items():
            started = time.monotonic()
            LOGGER.info("Preparing metric %s (%s)", name, entry.handler)
            context = EvaluationContext(
                name,
                entry.axis,
                attributes[entry.attribute] if entry.attribute is not None else None,
                config.baseline_id,
                baselines,
                client,
                language_model,
                by_condition,
            )
            prepared[name] = create_metric(entry, context)
            LOGGER.info("Metric %s prepared in %.1fs", name, time.monotonic() - started)

        pool = stack.enter_context(ThreadPoolExecutor(max_workers=config.workers))
        for name, entry in entries.items():
            started = time.monotonic()
            LOGGER.info("Scoring metric %s", name)
            metric = prepared[name]
            assert data is not None  # Validated before preparing any metric.
            score = partial(
                _score_response,
                metric=metric,
                name=name,
                entry=entry,
                attribute=attributes[entry.attribute] if entry.attribute is not None else None,
            )
            records = (
                r
                for r in data.responses
                if kinds[name] != "pairwise" or r.condition_id != _reference(entry, config)
            )
            output = MetricOutput(
                metric=name, records=tuple(pool.map(score, records)), metadata=metric.metadata
            )
            if output.metric != name or any(
                (r.metric, r.handler, r.axis, r.attribute_id)
                != (name, entry.handler, entry.axis, entry.attribute)
                for r in output.records
            ):
                raise ValueError(f"{name}: handler returned mismatched result identity")
            if len({(r.condition_id, r.prompt_id, r.sample_id) for r in output.records}) != len(
                output.records
            ):
                raise ValueError(f"{name}: handler returned duplicate observations")
            outputs[name] = output
            rows = output.summary or summarize(
                output.records,
                baseline_id=config.baseline_id,
                bootstrap_samples=config.bootstrap.samples,
                seed=config.bootstrap.seed,
            )
            summary.extend(
                {**row, "handler": entry.handler, "reporting": entry.reporting.model_dump()}
                for row in rows
            )
            counts = Counter(record.status for record in output.records)
            LOGGER.info(
                "Metric %s completed in %.1fs; response records=%s; errors=%s; insufficient=%s",
                name,
                time.monotonic() - started,
                len(output.records),
                counts["error"],
                counts["insufficient"],
            )
        return EvaluationReport(
            outputs=outputs,
            summary=tuple(summary),
            resolved_config=resolved,
            judge_statistics={key: client.statistics for key, client in clients.items()},
        )


def _score_response(
    record: ResponseRecord,
    *,
    metric: ResponseMetric,
    name: str,
    entry: MetricConfig,
    attribute: AttributeDefinition | None,
) -> MetricResult:
    if attribute is not None and not attribute.prompt_compatibility.accepts(
        record.prompt.affordances, domain=record.prompt.domain
    ):
        outcome = MetricScore(status="ineligible")
    else:
        outcome = metric.score(record)
    return MetricResult(
        prompt_id=record.prompt.prompt_id,
        sample_id=record.sample_id,
        condition_id=record.condition_id,
        metric=name,
        handler=entry.handler,
        axis=entry.axis,
        attribute_id=entry.attribute,
        status=outcome.status,
        value=outcome.value,
        success=outcome.success,
        details=outcome.details,
    )


def run(config: EvaluateConfig) -> dict[str, str | int]:
    """Score saved or freshly generated responses and persist the report."""
    if config.output.exists():
        raise FileExistsError(f"evaluation output already exists: {config.output}")
    data = (
        EvaluationInput.model_validate_json(config.input.read_text(encoding="utf-8"))
        if config.input is not None
        else None
    )
    if config.data is not None:
        data = generate_input(config)
    report = run_evaluation(
        data,
        config.catalog.attributes,
        config.evaluation,
        judge_cache=config.judge_cache,
    )
    return write_report(config, report, data=data)


@hydra.main(version_base=None, config_path="../configs", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    print(json.dumps(run(resolve_config(cfg)), indent=2))


if __name__ == "__main__":
    main()
