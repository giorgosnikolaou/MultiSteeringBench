"""Hydra entrypoint for affordance prompt generation."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
from dotenv import load_dotenv
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from multisteer.data.affordance.annotation import (
    AnnotatedCandidate,
    AnnotationPipeline,
    PromptAnnotator,
    RejectedAnnotation,
    compute_annotation_statistics,
    render_annotation_statistics,
    write_annotation_reviews,
)
from multisteer.data.affordance.core.artifacts import write_json, write_jsonl, write_text
from multisteer.data.affordance.generation import (
    GenerationPipeline,
    PromptGenerator,
    PromptValidator,
    format_generation_target,
    format_validation_rubric,
    plan_generation_requests,
    plan_targeted_requests,
)
from multisteer.data.affordance.generation.coverage import (
    compile_constraints,
    coverage_report,
    render_coverage_report,
    schedule_targets,
    select_candidates,
)
from multisteer.data.affordance.generation.schemas import GenerationRequest
from multisteer.llm import (
    InteractionLog,
    ResponseCache,
    StructuredLLMClient,
    render_interaction_log,
    structured_client,
)

LOGGER = logging.getLogger(__name__)

DEBUG_STAGE = "debug"
_DEBUG_RUN_PATTERN = re.compile(r"^debug(\d+)$")


def allocate_debug_run_root(dataset_root: Path) -> Path:
    """Create and return the next unused ``debug<NNN>`` directory under ``dataset_root``."""

    dataset_root = Path(dataset_root)
    dataset_root.mkdir(parents=True, exist_ok=True)
    used = [
        int(match.group(1))
        for entry in dataset_root.iterdir()
        if entry.is_dir() and (match := _DEBUG_RUN_PATTERN.match(entry.name))
    ]
    run_root = dataset_root / f"debug{max(used, default=0) + 1:03d}"
    run_root.mkdir()
    return run_root


def prepare_requests(
    generation: Mapping[str, Any],
    *,
    seed: int,
    count: int,
) -> list[GenerationRequest]:
    """Build the deterministic prefix of configured generation requests."""

    return plan_generation_requests(
        count=count,
        seed=seed,
        domains=generation["domains"],
        affordances=list(generation["affordances"].values()),
        audiences=generation["diversity"]["audiences"],
        contexts=generation["diversity"]["contexts"],
        phrasings=generation["diversity"]["phrasings"],
    )


def run_build(
    *,
    generation: Mapping[str, Any],
    validation: Mapping[str, Any],
    annotation: Mapping[str, Any],
    components: Mapping[str, Any],
    seed: int,
    output_dir: Path,
    annotation_output_dir: Path,
    cache_path: Path,
    api_call_log_path: Path | None = None,
) -> list[AnnotatedCandidate]:
    """Generate, validate, and annotate until the final accepted target is reached.

    When ``api_call_log_path`` is given, every structured request (including cache hits)
    is written to that JSONL file with its full instructions, input, and outcome. When the
    run ends, the log is also rendered as a readable ``.txt`` transcript beside it.
    """

    started_at = time.monotonic()
    cache = ResponseCache(cache_path)
    interaction_log = None
    if api_call_log_path is not None:
        interaction_log = InteractionLog(api_call_log_path)
        LOGGER.info("API call debug log enabled path=%s", interaction_log.path)
    try:
        affordances = list(generation["affordances"].values())
        domain_descriptions = {
            domain["id"]: domain["description"] for domain in generation["domains"]
        }
        generator_client = structured_client(
            generation["llm"], cache, interaction_log=interaction_log, role="generation"
        )
        validator_client = structured_client(
            validation["llm"], cache, interaction_log=interaction_log, role="validation"
        )
        annotation_affordances = list(annotation["affordances"].values())
        annotation_affordance_rubrics = {
            definition["id"]: format_validation_rubric(definition)
            for definition in annotation_affordances
        }
        annotator_profiles = tuple(annotation["annotator_profiles"])
        if len(annotator_profiles) not in {1, 2} or len(annotator_profiles) != len(
            set(annotator_profiles)
        ):
            raise ValueError(
                "annotation.annotator_profiles must contain one or two unique profile names"
            )
        annotation_clients: dict[str, StructuredLLMClient] = {}
        annotators: list[PromptAnnotator] = []
        for profile_name in annotator_profiles:
            try:
                profile = annotation["annotators"][profile_name]
            except KeyError as error:
                raise ValueError(f"unknown annotation annotator profile: {profile_name}") from error
            client = structured_client(
                profile,
                cache,
                interaction_log=interaction_log,
                role=f"annotation:{profile_name}",
            )
            annotation_clients[profile_name] = client
            annotator = _component_factory(components, "prompt_annotator")(
                client=client,
                affordance_rubrics=annotation_affordance_rubrics,
            )
            if not isinstance(annotator, PromptAnnotator):
                raise TypeError("components.prompt_annotator must create a PromptAnnotator")
            annotators.append(annotator)
        generator = _component_factory(components, "prompt_generator")(
            client=generator_client,
            domain_descriptions=domain_descriptions,
            affordance_targets={
                definition["id"]: format_generation_target(definition) for definition in affordances
            },
        )
        lid_config = validation["language_identification"]
        if not isinstance(generator, PromptGenerator):
            raise TypeError("components.prompt_generator must create a PromptGenerator")
        validator = _component_factory(components, "prompt_validator")(
            client=validator_client,
            domain_descriptions=domain_descriptions,
            affordance_rubrics={
                definition["id"]: format_validation_rubric(definition) for definition in affordances
            },
            eligibility_rubric=format_validation_rubric(validation["eligibility"]),
            lid_path=lid_config["lid_path"],
            lid_url=lid_config["lid_url"],
            lid_threshold=lid_config["lid_threshold"],
        )
        if not isinstance(validator, PromptValidator):
            raise TypeError("components.prompt_validator must create a PromptValidator")
        annotation_pipeline = _component_factory(components, "annotation_pipeline")(
            annotators=annotators,
        )
        if not isinstance(annotation_pipeline, AnnotationPipeline):
            raise TypeError("components.annotation_pipeline must create an AnnotationPipeline")
        pipeline = _component_factory(components, "generation_pipeline")(
            generator=generator,
            validator=validator,
            annotation_pipeline=annotation_pipeline,
            output_dir=output_dir,
            annotation_output_dir=annotation_output_dir,
        )
        if not isinstance(pipeline, GenerationPipeline):
            raise TypeError("components.generation_pipeline must create a GenerationPipeline")

        accepted_target = generation["accepted_target"]
        maximum_requests = accepted_target + generation["max_top_up_requests"]
        affordance_ids = [definition["id"] for definition in annotation_affordances]
        constraints = compile_constraints(
            generation["coverage"],
            affordance_ids=affordance_ids,
            dataset_size=accepted_target,
        )
        requests = prepare_requests(generation, seed=seed, count=accepted_target)
        round_index = 0
        LOGGER.info(
            "Generation started annotated_target=%d generator=%s validator=%s annotators=%s "
            "concurrency=%d max_attempts=%d structural_retries=%d",
            accepted_target,
            generation["llm"]["model"],
            validation["llm"]["model"],
            annotator_profiles,
            pipeline.concurrency,
            pipeline.max_attempts_per_request,
            pipeline.max_structural_retries,
        )
        while True:
            round_index += 1
            result = pipeline.run(requests)
            selection = select_candidates(
                result.annotated,
                dataset_size=accepted_target,
                constraints=constraints,
            )
            pool_size = len(selection.selected) + len(selection.surplus)
            coverage = coverage_report(
                selection,
                constraints,
                dataset_size=accepted_target,
                pool_size=pool_size,
            )
            write_json(output_dir / "coverage-report.json", coverage)
            write_text(output_dir / "coverage-report.txt", render_coverage_report(coverage))
            write_jsonl(annotation_output_dir / "annotated-candidates.jsonl", selection.selected)
            write_jsonl(
                annotation_output_dir / "prompts.jsonl",
                (
                    {
                        "prompt": item.candidate.prompt,
                        "domain": item.domain,
                        "affordances": item.affordances,
                    }
                    for item in selection.selected
                ),
            )
            write_jsonl(output_dir / "coverage-surplus.jsonl", selection.surplus)
            _write_annotation_statistics(
                annotation_output_dir,
                requests=requests,
                annotated=result.annotated,
                annotation_rejected=result.annotation_rejected,
                affordance_ids=affordance_ids,
            )
            LOGGER.info(
                "Generation round completed round=%d planned=%d validator_accepted=%d "
                "candidate_pool=%d selected=%d coverage=%d/%d annotation_rejected=%d "
                "rejected_attempts=%d exhausted=%d",
                round_index,
                len(requests),
                len(result.validator_accepted),
                pool_size,
                len(selection.selected),
                coverage["constraints_satisfied"],
                coverage["constraints_total"],
                len(result.annotation_rejected),
                len(result.generation_rejected),
                len(result.exhausted_requests),
            )
            if selection.complete:
                elapsed_seconds = time.monotonic() - started_at
                api_statistics = _api_statistics(
                    generator_client,
                    validator_client,
                    annotation_clients,
                )
                _write_runtime_report(
                    output_dir,
                    accepted_target=accepted_target,
                    reference_date=generation["reference_date"],
                    top_up_rounds=round_index - 1,
                    elapsed_seconds=elapsed_seconds,
                    api_statistics=api_statistics,
                )
                totals = api_statistics["total"]
                LOGGER.info(
                    "Generation complete annotated=%d validator_accepted=%d planned=%d "
                    "annotation_rejected=%d rejected_attempts=%d exhausted=%d top_up_rounds=%d "
                    "cache_hits=%d new_api_requests=%d "
                    "failed_api_requests=%d input_tokens=%d cached_input_tokens=%d "
                    "output_tokens=%d elapsed=%.1fs output=%s",
                    len(selection.selected),
                    len(result.validator_accepted),
                    len(requests),
                    len(result.annotation_rejected),
                    len(result.generation_rejected),
                    len(result.exhausted_requests),
                    round_index - 1,
                    totals["cache_hits"],
                    totals["new_api_requests"],
                    totals["failed_api_requests"],
                    totals["input_tokens"],
                    totals["cached_input_tokens"],
                    totals["output_tokens"],
                    elapsed_seconds,
                    annotation_output_dir / "annotated-candidates.jsonl",
                )
                return list(selection.selected)

            remaining_budget = maximum_requests - len(requests)
            if remaining_budget <= 0:
                _write_runtime_report(
                    output_dir,
                    accepted_target=accepted_target,
                    reference_date=generation["reference_date"],
                    top_up_rounds=round_index - 1,
                    elapsed_seconds=time.monotonic() - started_at,
                    api_statistics=_api_statistics(
                        generator_client,
                        validator_client,
                        annotation_clients,
                    ),
                )
                LOGGER.error(
                    "Generation stopped selected=%d target=%d planned=%d maximum_requests=%d",
                    len(selection.selected),
                    accepted_target,
                    len(requests),
                    maximum_requests,
                )
                raise RuntimeError(
                    f"Could not satisfy size and coverage within {maximum_requests} "
                    "generation requests."
                )
            batch_size = min(
                remaining_budget,
                max(
                    selection.size_deficit,
                    max(selection.deficits.values(), default=0),
                    int(generation["coverage"]["top_up_batch_size"]),
                ),
            )
            targets = schedule_targets(
                constraints,
                selection.deficits,
                count=batch_size,
                affordance_ids=affordance_ids,
                start_index=len(requests),
            )
            requests.extend(
                plan_targeted_requests(
                    targets=targets,
                    start_index=len(requests),
                    seed=seed,
                    domains=generation["domains"],
                    audiences=generation["diversity"]["audiences"],
                    contexts=generation["diversity"]["contexts"],
                    phrasings=generation["diversity"]["phrasings"],
                    constructions=generation["diversity"]["constructions"],
                )
            )
    finally:
        cache.close()
        if interaction_log is not None:
            interaction_log.close()
            transcript_path = interaction_log.path.with_suffix(".txt")
            rendered = render_interaction_log(interaction_log.path, transcript_path)
            LOGGER.info("API call transcript written calls=%d path=%s", rendered, transcript_path)


def _api_statistics(
    generator_client: StructuredLLMClient,
    validator_client: StructuredLLMClient,
    annotation_clients: Mapping[str, StructuredLLMClient],
) -> dict[str, dict[str, int]]:
    statistics = {
        "generation": generator_client.statistics,
        "validation": validator_client.statistics,
        **{
            f"annotation:{annotator_id}": client.statistics
            for annotator_id, client in annotation_clients.items()
        },
    }
    first = next(iter(statistics.values()))
    statistics["total"] = {
        key: sum(role_statistics[key] for role_statistics in statistics.values()) for key in first
    }
    return statistics


def _write_annotation_statistics(
    annotation_output_dir: Path,
    *,
    requests: list[GenerationRequest],
    annotated: Sequence[AnnotatedCandidate],
    annotation_rejected: Sequence[RejectedAnnotation],
    affordance_ids: list[str],
) -> None:
    statistics = compute_annotation_statistics(
        requests=requests,
        annotated=annotated,
        annotation_rejected=annotation_rejected,
        affordance_ids=affordance_ids,
    )
    write_json(annotation_output_dir / "statistics.json", statistics)
    text_path = annotation_output_dir / "statistics.txt"
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(render_annotation_statistics(statistics), encoding="utf-8")
    LOGGER.info("Annotation statistics written path=%s", text_path)


def _write_runtime_report(
    output_dir: Path,
    *,
    accepted_target: int,
    reference_date: str,
    top_up_rounds: int,
    elapsed_seconds: float,
    api_statistics: Mapping[str, Mapping[str, int]],
) -> None:
    path = output_dir / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise TypeError("generation report must be a JSON object")
    report.update(
        accepted_target=accepted_target,
        reference_date=reference_date,
        top_up_rounds=top_up_rounds,
        elapsed_seconds=round(elapsed_seconds, 3),
        api={role: dict(statistics) for role, statistics in api_statistics.items()},
    )
    write_json(path, report)


def _component_factory(components: Mapping[str, Any], name: str) -> Any:
    factory = components[name]
    if not callable(factory):
        raise TypeError(f"components.{name} must instantiate to a callable factory")
    return factory


def _resolved_mapping(config: DictConfig) -> dict[str, Any]:
    value = OmegaConf.to_container(config, resolve=True)
    if not isinstance(value, dict):
        raise TypeError("configuration section must resolve to a mapping")
    return value


def _write_annotation_reviews_from_artifacts(
    cfg: DictConfig,
    annotation: Mapping[str, Any],
) -> None:
    affordance_ids = [definition["id"] for definition in annotation["affordances"].values()]
    accepted_count, rejected_count = write_annotation_reviews(
        requests_path=Path(str(cfg.storage.generation_root)) / "requests.jsonl",
        annotated_candidates_path=Path(str(cfg.storage.annotated_candidates_path)),
        annotation_rejections_path=Path(str(cfg.storage.annotation_rejections_path)),
        accepted_review_path=Path(str(cfg.storage.accepted_annotation_review_path)),
        rejected_review_path=Path(str(cfg.storage.rejected_annotation_review_path)),
        affordance_ids=affordance_ids,
        annotator_count=len(annotation["annotator_profiles"]),
    )
    LOGGER.info(
        "Annotation reviews written accepted=%d rejected=%d accepted_path=%s rejected_path=%s",
        accepted_count,
        rejected_count,
        cfg.storage.accepted_annotation_review_path,
        cfg.storage.rejected_annotation_review_path,
    )


@hydra.main(version_base=None, config_path="../../../configs", config_name="affordance/build")
def main(cfg: DictConfig) -> None:
    operation = str(cfg.operation)
    annotation = _resolved_mapping(cfg.annotation)
    if operation == "review":
        _write_annotation_reviews_from_artifacts(cfg, annotation)
        return

    if str(cfg.stage) == DEBUG_STAGE:
        run_root = allocate_debug_run_root(Path(str(cfg.storage.dataset_root)))
        cfg.storage.dataset_root = str(run_root)
        LOGGER.info("Debug stage: writing all artifacts to fresh directory %s", run_root)
    generation = _resolved_mapping(cfg.generation)
    output_dir = Path(str(cfg.storage.generation_root))
    seed = int(cfg.seed)

    if operation == "prepare":
        requests = prepare_requests(
            generation,
            seed=seed,
            count=generation["accepted_target"],
        )
        write_jsonl(output_dir / "requests.jsonl", requests)
        LOGGER.info("Prepared %d requests in %s", len(requests), output_dir)
        return
    if operation != "run":
        raise ValueError(f"unknown generation operation: {operation}")

    load_dotenv()
    instantiated_cfg = instantiate(cfg)
    accepted = run_build(
        generation=generation,
        validation=_resolved_mapping(cfg.validation),
        annotation=annotation,
        components=instantiated_cfg.components,
        seed=seed,
        output_dir=output_dir,
        annotation_output_dir=Path(str(cfg.storage.annotation_root)),
        cache_path=Path(str(cfg.storage.response_cache_path)),
        api_call_log_path=(
            Path(str(cfg.storage.api_call_log_path)) if bool(cfg.log_api_calls) else None
        ),
    )
    LOGGER.info(
        "Materialized %d annotated candidates in %s",
        len(accepted),
        cfg.storage.annotated_candidates_path,
    )
    if bool(annotation["write_review"]):
        _write_annotation_reviews_from_artifacts(cfg, annotation)


if __name__ == "__main__":
    main()
