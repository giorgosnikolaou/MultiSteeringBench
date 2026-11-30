"""Final evaluation of calibrated operating points.

For every calibration study, the selected trial (``best.json``) answers the attribute set's
evaluation-split prompts and both utility benchmarks, beside two references from the
unmodified model: ``unsteered`` and ``prompted`` (the attributes requested as positive
instructions). Every condition samples with the model's recommended decoding and seeded
samples per prompt. LLM judges then score attribute success, task engagement and language
quality.

    uv run --extra evaluation python -m multisteer.final_evaluation \
        name=v1 model=Qwen3-8B 'study_prefixes=[qwen3-8b-v130-vllm]'

One run evaluates one model (``model=<preset>``); its preset's ``recommended_decoding`` supplies
the sampling.

A run works in two phases per shard of studies:

1. References: a plain worker per model (no steering hooks) generates the unsteered and
   prompted responses, once per prompt set, into the shared response cache.
2. Studies: a worker per steering plan and method generates each study's steered responses,
   reads the references from the cache, scores the benchmarks, and hands the evaluation
   panel to a background thread for judging while the GPU moves on to the next study.

A study is finished once its ``summary.json`` exists; reruns skip finished studies and
reuse cached responses for interrupted ones.
"""

import json
import logging
import shutil
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, cast

import hydra
import numpy as np
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from pydantic import Field, model_validator

from multisteer.core import FrozenModel, Identifier
from multisteer.data.datasets.models import AffordanceRecord
from multisteer.data.datasets.registry import DataConfig, load_data
from multisteer.data.datasets.training import AttributeDataset, AttributeDefinition
from multisteer.evaluate import run_evaluation
from multisteer.evaluation.models import (
    Condition,
    EvaluationConfig,
    EvaluationInput,
    EvaluationReport,
    MetricResult,
)
from multisteer.evaluation.utility.benchmarks import BENCHMARK_TASKS, BenchmarkResult, run_benchmark
from multisteer.extract_activations import CatalogConfig, ModelConfig
from multisteer.generation import select_prompts
from multisteer.hashing import canonical_json, sha256_text
from multisteer.model.client import ModelWorker
from multisteer.utility_benchmarks import (
    REFERENCE_CONDITIONS,
    ConditionGenerator,
    ConditionId,
    StudySelection,
    _merge,
    _worker,
    load_study,
    model_id,
)

LOGGER = logging.getLogger(__name__)
CONDITIONS: tuple[ConditionId, ...] = ("unsteered", "prompted", "steered")


class FinalEvaluationConfig(FrozenModel):
    name: Identifier
    # Each study writes to output/<study name>.
    output: Path
    calibration_root: Path = Path("artifacts/calibration")
    # Every study directory named <prefix>-*, in prefix order; and/or explicit directories.
    study_prefixes: tuple[str, ...] = ()
    studies: tuple[Path, ...] = ()
    # Parallel jobs take contiguous shards of the studies, grouped by attribute set.
    shard_index: int = Field(default=0, ge=0)
    shard_count: int = Field(default=1, gt=0)
    data: DataConfig
    prompts_per_case: int = Field(default=100, gt=0)
    samples_per_prompt: int = Field(default=3, gt=0)
    instruction_seed: int = 8
    # The protocol's generation settings, deep-merged onto each study's saved generation config
    # so the study contributes only its model, steering and attributes: shared settings (seeds,
    # engine, batch), then the panel's and the benchmarks' own settings (answer budgets).
    generation: dict[str, Any] = Field(default_factory=dict)
    panel_generation: dict[str, Any] = Field(default_factory=dict)
    benchmark_generation: dict[str, Any] = Field(default_factory=dict)
    # "recommended" samples with the model config's recommended_decoding; "study" keeps the
    # study's own decoding.
    decoding: Literal["study", "recommended"] = "recommended"
    benchmarks: tuple[str, ...] = ("gsm8k_platinum", "mmlu_redux")
    # Number of questions in a seeded random subset; null scores every question.
    benchmark_limit: int | None = Field(default=None, gt=0)
    subset_seed: int = 8
    # General metrics (judges and diagnostics); each study adds its attribute metrics.
    evaluation: EvaluationConfig
    llm_api: dict[str, Any] = Field(default_factory=dict)
    judge_cache: Path
    response_cache: Path
    bootstrap_samples: int = Field(default=2000, ge=0)
    # The selected model preset (model=<preset>): every study must use it. Its weights still
    # load from each study's saved config, which pins the calibration revision.
    model: ModelConfig

    @model_validator(mode="after")
    def valid_selection(self) -> "FinalEvaluationConfig":
        if self.shard_index >= self.shard_count:
            raise ValueError("shard_index must be smaller than shard_count")
        if not self.study_prefixes and not self.studies:
            raise ValueError("select studies with study_prefixes or studies")
        if unknown := set(self.benchmarks) - BENCHMARK_TASKS.keys():
            raise ValueError(f"unknown benchmarks: {sorted(unknown)}")
        if self.data.args.get("split") not in (None, "evaluation"):
            raise ValueError("final evaluation requires the evaluation split")
        if self.evaluation.baseline_id != "unsteered":
            raise ValueError("the evaluation baseline must be the unsteered condition")
        if self.decoding == "recommended" and not self.model.recommended_decoding:
            raise ValueError(f"{model_id(self.model)} has no recommended_decoding in its preset")
        return self


class StudyPlan(FrozenModel):
    """One study's two generation settings: the evaluation panel and the benchmarks."""

    study: Path
    output: Path
    evaluation: StudySelection
    benchmark: StudySelection
    mast: str | None


def enumerate_studies(config: FinalEvaluationConfig) -> list[Path]:
    """Explicit studies first, then each prefix's studies in name order, without repeats."""
    found = list(config.studies)
    for prefix in config.study_prefixes:
        found.extend(
            sorted(
                path
                for path in config.calibration_root.glob(f"{prefix}-*")
                if (path / "config.json").is_file()
            )
        )
    return list(dict.fromkeys(path.resolve() for path in found))


def check_models(studies: Sequence[Path], model: ModelConfig) -> None:
    """Every study must use the selected model: one model per run."""
    wrong = {}
    for study in studies:
        saved = json.loads((study / "config.json").read_text(encoding="utf-8"))
        if model_id(saved["model"]) != model_id(model):
            wrong[study.name] = model_id(saved["model"])
    if wrong:
        listed = ", ".join(f"{name} ({found})" for name, found in sorted(wrong.items())[:5])
        raise ValueError(
            f"{len(wrong)} studies do not use the selected model {model_id(model)}: {listed}"
        )


def case_key(study: Path) -> tuple[str, ...]:
    """The study's attribute set: studies of one set share prompts and prompted references."""
    config = json.loads((study / "config.json").read_text(encoding="utf-8"))
    return tuple(sorted(config["attributes"]))


def shard(studies: Sequence[Path], index: int, count: int) -> list[Path]:
    """One contiguous slice of the studies ordered by attribute set, then name.

    Keeping an attribute set's studies together means a job generates most of its prompted
    references itself instead of waiting for another job to generate them.
    """
    ordered = sorted(studies, key=lambda study: (case_key(study), study.name))
    return [
        study for position, study in enumerate(ordered) if position * count // len(ordered) == index
    ]


def plan_study(study: Path, config: FinalEvaluationConfig) -> StudyPlan:
    common = _merge(config.generation, {"samples_per_prompt": config.samples_per_prompt})
    load = {"decoding": config.decoding, "model": config.model}
    panel = _merge(
        config.panel_generation, {"max_prompts_per_attribute_set": config.prompts_per_case}
    )
    evaluation = load_study(study, generation=_merge(common, panel), **load)
    benchmark = load_study(study, generation=_merge(common, config.benchmark_generation), **load)
    if evaluation.generation.vllm != benchmark.generation.vllm:
        raise ValueError("the evaluation panel and the benchmarks must share one engine")
    saved = json.loads((study / "config.json").read_text(encoding="utf-8"))
    return StudyPlan(
        study=study,
        output=config.output / study.name,
        evaluation=evaluation,
        benchmark=benchmark,
        mast=saved.get("mast"),
    )


class PromptPanels:
    """Each attribute set's evaluation prompts, selected once from the evaluation split."""

    def __init__(self, data: DataConfig) -> None:
        self.data = data
        self._datasets: dict[str, AttributeDataset] = {}
        self._panels: dict[tuple[str, tuple[str, ...]], tuple[Any, dict[str, Any]]] = {}

    def __call__(self, plan: StudyPlan) -> tuple[tuple[AffordanceRecord, ...], dict[str, Any]]:
        saved = json.loads((plan.study / "config.json").read_text(encoding="utf-8"))
        catalog = CatalogConfig.model_validate(saved["catalog"])
        key = sha256_text(canonical_json(catalog.model_dump(mode="json")))
        if key not in self._datasets:
            self._datasets[key] = AttributeDataset(
                snapshot=load_data(self.data), **catalog.model_dump()
            )
        attributes = tuple(plan.evaluation.attributes)
        panel_key = (key, attributes)
        if panel_key not in self._panels:
            self._panels[panel_key] = select_prompts(
                self._datasets[key], attributes, plan.evaluation.generation
            )
        return self._panels[panel_key]


def _generators(
    plan: StudyPlan,
    selection: StudySelection,
    workers: Mapping[ConditionId, ModelWorker | None],
    config: FinalEvaluationConfig,
    log_dir: Path,
) -> dict[ConditionId, ConditionGenerator]:
    return {
        condition: ConditionGenerator(
            selection,
            condition,
            worker,
            instruction_seed=config.instruction_seed,
            log_path=log_dir / f"{condition}.generation.log",
            cache=config.response_cache,
        )
        for condition, worker in workers.items()
    }


def _benchmark(
    plan: StudyPlan,
    benchmark: str,
    generators: Mapping[ConditionId, ConditionGenerator],
    config: FinalEvaluationConfig,
) -> BenchmarkResult:
    return run_benchmark(
        benchmark,
        dict(generators),
        baseline_id="unsteered",
        reference_ids=("prompted",) if "prompted" in generators else (),
        samples_per_prompt=plan.benchmark.generation.samples_per_prompt,
        limit=config.benchmark_limit,
        subset_seed=config.subset_seed,
        seed=plan.benchmark.generation.seed,
        bootstrap_samples=config.bootstrap_samples,
    )


def generate_references(
    plans: Sequence[StudyPlan],
    panels: PromptPanels,
    worker: ModelWorker,
    config: FinalEvaluationConfig,
) -> None:
    """Cache every reference these studies need; existing entries are reused."""
    log_dir = config.output / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for plan in plans:
        prompts, _ = panels(plan)
        references = dict.fromkeys(REFERENCE_CONDITIONS, worker)
        for generate in _generators(plan, plan.evaluation, references, config, log_dir).values():
            generate(prompts)
        for benchmark in config.benchmarks:
            generators = _generators(plan, plan.benchmark, references, config, log_dir)
            _benchmark(plan, benchmark, generators, config)


def run_study(
    plan: StudyPlan,
    panels: PromptPanels,
    worker: ModelWorker,
    config: FinalEvaluationConfig,
) -> tuple[EvaluationInput, dict[str, Any]]:
    """Generate one study's steered responses and score its benchmarks (GPU work)."""
    output = plan.output
    output.mkdir(parents=True, exist_ok=True)
    workers = {
        condition: None if condition in REFERENCE_CONDITIONS else worker for condition in CONDITIONS
    }
    prompts, selection = panels(plan)
    generators = _generators(plan, plan.evaluation, workers, config, output)
    responses = {condition: generate(prompts) for condition, generate in generators.items()}
    attributes = tuple(plan.evaluation.attributes)
    data = EvaluationInput(
        conditions=(
            Condition(id="unsteered"),
            Condition(
                id="prompted",
                targeted_attributes=attributes,
                metadata={"control": "positive_instruction", "seed": config.instruction_seed},
            ),
            Condition(
                id="steered",
                targeted_attributes=attributes,
                metadata={"trial": plan.evaluation.trial},
            ),
        ),
        responses=tuple(record for records in responses.values() for record in records),
        metadata={
            "study": str(plan.study),
            "mast": plan.mast,
            "selection": selection,
            "generation": plan.evaluation.generation.model_dump(mode="json"),
            "response_cache_keys": {c: g.cache_key for c, g in generators.items()},
        },
    )
    benchmarks: dict[str, Any] = {}
    for benchmark in config.benchmarks:
        directory = output / "benchmarks" / benchmark
        directory.mkdir(parents=True, exist_ok=True)
        bench_generators = _generators(plan, plan.benchmark, workers, config, directory)
        result = _benchmark(plan, benchmark, bench_generators, config)
        with (directory / "samples.jsonl").open("w", encoding="utf-8") as handle:
            for row in result.samples:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        benchmarks[benchmark] = {
            "task": result.task,
            "doc_ids": list(result.doc_ids),
            "response_cache_keys": {c: g.cache_key for c, g in bench_generators.items()},
            **result.summary,
        }
    return data, benchmarks


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(path)


def _bootstrap(values: np.ndarray, samples: int, seed: int) -> dict[str, Any]:
    estimate: dict[str, Any] = {"mean": float(values.mean()), "n_prompts": int(values.size)}
    if samples and values.size > 1:
        rng = np.random.default_rng(seed)
        means = values[rng.integers(0, values.size, size=(samples, values.size))].mean(axis=1)
        estimate["ci95"] = [float(x) for x in np.percentile(means, [2.5, 97.5])]
    return estimate


# How an attribute's calibration field reads one observation: success rate -> pass/fail;
# mean -> the metric's value (uppercase: the share of capital letters).
SCORE_BY_FIELD = {"success_rate.mean": "success", "mean": "value"}


def attribute_scores(attributes: Mapping[str, AttributeDefinition]) -> dict[str, str]:
    """Score each attribute on the field calibration optimised for it."""
    scores = {}
    for name, attribute in attributes.items():
        field = attribute.calibration.field
        if field not in SCORE_BY_FIELD:
            raise ValueError(f"{name}: no observation-level score for calibration field {field!r}")
        scores[name] = SCORE_BY_FIELD[field]
    return scores


def steering_summary(
    records: Sequence[MetricResult],
    scores: Mapping[str, str],
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Attribute score per condition and its paired gain over unsteered.

    ``scores`` maps each attribute to the observation score its calibration field uses:
    ``success`` (pass/fail) or ``value`` (uppercase's share of capital letters). Samples are
    averaged within each prompt and attribute, then attributes within each prompt, so the
    bootstrap resamples prompts. Joint success (every attribute passed on one response) and
    the number of attributes passed use pass/fail for every attribute (appendix).
    """
    attributes = tuple(scores)
    observed: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    by_response: dict[tuple[str, str, int], dict[str, bool]] = defaultdict(dict)
    for row in records:
        if row.metric not in scores or row.status != "ok" or row.success is None:
            continue
        value = float(row.success) if scores[row.metric] == "success" else row.value
        observed[(row.condition_id, row.prompt_id, row.metric)].append(float(value))
        by_response[(row.condition_id, row.prompt_id, row.sample_id)][row.metric] = row.success
    prompts = sorted({prompt for (_, prompt, _) in observed})
    per_condition: dict[str, dict[str, float]] = {}
    for condition in CONDITIONS:
        per_prompt = {}
        for prompt in prompts:
            values = [
                np.mean(observed[(condition, prompt, attribute)])
                for attribute in attributes
                if observed.get((condition, prompt, attribute))
            ]
            if len(values) == len(attributes):
                per_prompt[prompt] = float(np.mean(values))
        per_condition[condition] = per_prompt
    summary: dict[str, Any] = {
        "scored_by": dict(scores),
        "attribute_score": {
            condition: _bootstrap(
                np.array(list(per_condition[condition].values())), bootstrap_samples, seed
            )
            for condition in CONDITIONS
            if per_condition[condition]
        },
        "gain_over_unsteered": {},
        "joint_success": {},
        "attributes_satisfied": {},
    }
    for condition in ("steered", "prompted"):
        shared = sorted(per_condition[condition].keys() & per_condition["unsteered"].keys())
        if shared:
            gains = np.array(
                [per_condition[condition][p] - per_condition["unsteered"][p] for p in shared]
            )
            summary["gain_over_unsteered"][condition] = _bootstrap(gains, bootstrap_samples, seed)
    for condition in CONDITIONS:
        complete = [
            judged
            for (cond, _, _), judged in by_response.items()
            if cond == condition and len(judged) == len(attributes)
        ]
        if complete:
            satisfied = [sum(judged.values()) for judged in complete]
            summary["joint_success"][condition] = float(
                np.mean([count == len(attributes) for count in satisfied])
            )
            summary["attributes_satisfied"][condition] = [
                satisfied.count(count) for count in range(len(attributes) + 1)
            ]
    return summary


def judge_study(
    plan: StudyPlan,
    data: EvaluationInput,
    benchmarks: dict[str, Any],
    config: FinalEvaluationConfig,
) -> dict[str, Any]:
    """Score the evaluation panel with the judges and write the study's summary (API work)."""
    attributes = plan.evaluation.attributes
    metrics = dict(config.evaluation.metrics)
    for name, attribute in attributes.items():
        metrics[name] = attribute.metric(config.llm_api)
    evaluation = config.evaluation.model_copy(update={"metrics": metrics})
    report = run_evaluation(data, attributes, evaluation, judge_cache=config.judge_cache)
    directory = plan.output / "evaluation"
    _write_evaluation(directory, data, report)
    seed = config.evaluation.bootstrap.seed
    summary = {
        "status": "complete",
        "name": config.name,
        "study": str(plan.study),
        "trial": plan.evaluation.trial,
        "model": plan.evaluation.model.model_args["pretrained_model_name_or_path"],
        "method": plan.evaluation.method.handler,
        "mast": plan.mast,
        "attributes": list(attributes),
        "prompts": data.metadata["selection"],
        "steering": steering_summary(
            report.records,
            attribute_scores(attributes),
            bootstrap_samples=config.bootstrap_samples,
            seed=seed,
        ),
        "metrics": _metric_summary(report.summary),
        "benchmarks": benchmarks,
        "generation": {
            "evaluation": plan.evaluation.generation.model_dump(mode="json"),
            "benchmarks": plan.benchmark.generation.model_dump(mode="json"),
        },
        "worker_identity": plan.evaluation.worker_identity(),
        "reference_identity": plan.evaluation.reference_identity(),
    }
    _write_json(plan.output / "summary.json", summary)
    return summary


def _metric_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-metric, per-condition estimates: means, success rates and baseline deltas."""
    keep = (
        "mean",
        "ci95",
        "n",
        "n_prompts",
        "coverage",
        "success_rate",
        "baseline_delta",
        "success_delta",
    )
    result: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in rows:
        result[row["metric"]][row["condition_id"]] = {k: row[k] for k in keep if k in row}
    return dict(result)


def _write_evaluation(directory: Path, data: EvaluationInput, report: EvaluationReport) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "input.json").write_text(data.model_dump_json(indent=2), encoding="utf-8")
    _write_json(directory / "summary.json", report.summary)
    _write_json(
        directory / "manifest.json",
        {
            "config": report.resolved_config.model_dump(mode="json"),
            "metric_metadata": {name: out.metadata for name, out in report.outputs.items()},
            "judge_statistics": report.judge_statistics,
        },
    )
    with (directory / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in report.records:
            handle.write(row.model_dump_json() + "\n")


def _no_operating_point(study: Path, config: FinalEvaluationConfig) -> None:
    _write_json(
        config.output / study.name / "summary.json",
        {"status": "no_operating_point", "name": config.name, "study": str(study)},
    )


def run(config: FinalEvaluationConfig) -> dict[str, Any]:
    selected = enumerate_studies(config)
    check_models(selected, config.model)
    studies = shard(selected, config.shard_index, config.shard_count) if selected else []
    LOGGER.info("Shard %d/%d: %d studies", config.shard_index, config.shard_count, len(studies))
    pending: list[StudyPlan] = []
    for study in studies:
        output = config.output / study.name
        if (output / "summary.json").exists():
            continue
        if output.exists():
            shutil.rmtree(output)  # an interrupted study; cached responses are reused
        if not (study / "best.json").exists():
            _no_operating_point(study, config)
            continue
        pending.append(plan_study(study, config))
    LOGGER.info("%d studies to evaluate", len(pending))
    panels = PromptPanels(config.data)

    by_reference: dict[str, list[StudyPlan]] = defaultdict(list)
    for plan in pending:
        by_reference[plan.benchmark.reference_identity()].append(plan)
    for plans in by_reference.values():
        worker = _worker(plans[0].benchmark, plain=True)
        try:
            generate_references(plans, panels, worker, config)
        finally:
            worker.close()

    groups: dict[str, list[StudyPlan]] = defaultdict(list)
    for plan in pending:
        groups[plan.benchmark.worker_group()].append(plan)
    failures: dict[str, str] = {}
    finished: list[str] = []
    # One study is judged while the next one generates; judging never runs ahead further.
    with ThreadPoolExecutor(max_workers=1) as judges:
        judging: tuple[StudyPlan, Future] | None = None

        def collect() -> None:
            nonlocal judging
            if judging is None:
                return
            plan, future = judging
            judging = None
            try:
                future.result()
                finished.append(plan.study.name)
            except Exception as exc:
                LOGGER.exception("Judging failed for %s", plan.study.name)
                failures[plan.study.name] = repr(exc)

        for plans in groups.values():
            worker = _worker(plans[0].benchmark, plain=False)
            try:
                for plan in plans:
                    LOGGER.info("Study %s", plan.study.name)
                    try:
                        data, benchmarks = run_study(plan, panels, worker, config)
                    except Exception as exc:
                        LOGGER.exception("Generation failed for %s", plan.study.name)
                        failures[plan.study.name] = repr(exc)
                        continue
                    collect()
                    judging = (plan, judges.submit(judge_study, plan, data, benchmarks, config))
            finally:
                worker.close()
        collect()
    result = {"finished": finished, "failed": failures, "shard": config.shard_index}
    if failures:
        raise RuntimeError(f"{len(failures)} studies failed: {json.dumps(failures, indent=2)}")
    return result


def resolve_config(cfg: DictConfig) -> FinalEvaluationConfig:
    raw = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))
    raw["evaluation"].pop("include_attribute_metrics", None)
    return FinalEvaluationConfig.model_validate(raw)


@hydra.main(version_base=None, config_path="../configs", config_name="final_evaluation")
def main(cfg: DictConfig) -> None:
    load_dotenv()  # Hugging Face token for the dataset; judge credentials
    print(json.dumps(run(resolve_config(cfg)), indent=2))


if __name__ == "__main__":
    main()
