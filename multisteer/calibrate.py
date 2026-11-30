"""Fit, generate, evaluate, and calibrate one joint attribute set with Optuna."""

import json
import logging
import os
import shutil
import signal
import subprocess
import time
from contextlib import contextmanager, suppress
from pathlib import Path

import hydra
import yaml
from omegaconf import DictConfig, OmegaConf

from multisteer import evaluate
from multisteer.activations.identity import _pin
from multisteer.calibration.config import (
    CalibrateConfig,
    materialize_parameter_value,
    resolve_config,
)
from multisteer.calibration.criteria import create_criterion
from multisteer.calibration.feasibility import (
    evaluate_atwu_feasibility,
    normalized_violation,
    uses_prompted_reference,
)
from multisteer.calibration.objective import ObjectiveError, evaluate_objective
from multisteer.calibration.study import (
    DurableStudy,
    RecoveryError,
    artifact_lock,
    atomic_bytes,
    atomic_json,
    commit_directory,
    fingerprint,
    fsync_directory,
    lock_path,
    read_json,
    study_lock,
    valid_directory,
)
from multisteer.data.datasets.registry import load_data
from multisteer.data.datasets.training import AttributeDataset
from multisteer.evaluate import EvaluateConfig
from multisteer.evaluation.models import Condition, EvaluationInput, EvaluationReport
from multisteer.fit import FitConfig, load_activation_reports
from multisteer.generation import GenerateConfig, generation_worker, select_prompts
from multisteer.hashing import canonical_json
from multisteer.methods.registry import MethodConfig, create_method
from multisteer.model.client import ModelWorker
from multisteer.prompting import materialize_positive_instructions

LOGGER = logging.getLogger(__name__)
_QUIET_STAGE_LOGGERS = ("httpx", "httpx2", "httpcore", "openai")
_UNORDERED_IDENTITY_FIELDS = frozenset(
    {"affordances", "requires_all", "requires_any", "prohibits", "domains"}
)


def _canonical_identity(value, field=None):
    """Normalize legacy set-valued arrays without reordering semantic sequences."""
    if isinstance(value, dict):
        return {key: _canonical_identity(item, key) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_canonical_identity(item) for item in value]
        if field in _UNORDERED_IDENTITY_FIELDS or isinstance(value, (set, frozenset)):
            items.sort(key=canonical_json)
        return items
    return value


def _fit_attribute_ids(config: CalibrateConfig) -> tuple[str, ...]:
    return config.fitting_attribute_ids


def _materialize_atwu_reference(config, dataset, selected_prompts):
    """Build the prompted ATWU control for one fixed prompt panel."""
    atwu = config.feasibility.atwu
    if not uses_prompted_reference(set(config.attributes), atwu):
        return None
    by_attribute = materialize_positive_instructions(
        dataset,
        selected_prompts,
        tuple(config.attributes),
        seed=atwu.instruction_seed,
    )
    return {
        "condition_id": atwu.prompted_condition_id,
        "instruction_seed": atwu.instruction_seed,
        "attributes": list(config.attributes),
        "instructions_by_attribute": by_attribute,
        "instructions": {
            prompt.prompt_id: "\n\n".join(
                by_attribute[attribute][prompt.prompt_id] for attribute in config.attributes
            )
            for prompt in selected_prompts
        },
    }


def prepare(config):
    """Resolve the experiment once, without allocating model weights."""
    activations = load_activation_reports(
        config.activation_reports,
        _fit_attribute_ids(config),
        pooling=config.method.args.get("pooling"),
    )
    raw = config.model_dump(mode="json")
    raw["output"] = str(config.output.resolve())
    raw["activation_reports"] = [str(path.resolve()) for path in config.activation_reports]
    model_identity = {}
    for kind, key in (("model", "model_args"), ("tokenizer", "tokenizer_args")):
        args = dict(raw["model"][key])
        reference = next(iter(activations.values())).manifest.identity.get(kind, {})
        if reference.get("revision"):
            args.setdefault("revision", reference["revision"])
        raw["model"][key], model_identity[kind] = _pin(args)
        for dataset in activations.values():
            source = dataset.manifest.identity.get(kind, {})
            if any(
                source[k] != model_identity[kind].get(k)
                for k in ("repo_id", "revision", "local_content")
                if k in source
            ):
                raise ValueError(f"{kind} does not match activation source")
    config = CalibrateConfig.model_validate(raw)
    for dataset in activations.values():
        if dataset.manifest.provenance.get("split") in {"calibration", "evaluation"}:
            raise ValueError("fitting requires training activations")

    snapshot = load_data(config.data)
    if snapshot.provenance.split in {"train", "evaluation"}:
        raise ValueError("generation requires calibration data")
    dataset = AttributeDataset(snapshot=snapshot, **config.catalog.model_dump())
    selected_prompts, selection = select_prompts(
        dataset, tuple(config.attributes), config.generation
    )
    if config.final_validation.enabled:
        validation_generation = config.generation.model_copy(
            update={
                "max_prompts_per_attribute_set": (
                    config.final_validation.max_prompts_per_attribute_set
                )
            }
        )
        validation_prompts, validation_selection = select_prompts(
            dataset, tuple(config.attributes), validation_generation
        )
    else:
        validation_prompts, validation_selection = selected_prompts, selection
    prompts = [p.model_dump(mode="json") for p in selected_prompts]
    full_prompts = [p.model_dump(mode="json") for p in validation_prompts]
    atwu_reference = _materialize_atwu_reference(config, dataset, selected_prompts)
    validation_atwu_reference = _materialize_atwu_reference(config, dataset, validation_prompts)
    scientific = config.model_dump(
        mode="json",
        exclude={
            "output",
            "fit_cache",
            "judge_cache",
            "dry_run",
            "cleanup",
            "recovery",
            "study",
        },
    )
    identity = _canonical_identity(
        {
            "protocol": 4,
            "config": scientific,
            **model_identity,
            "sampler": config.study.sampler,
            "initial_trials": config.study.initial_trials,
            "activations": {a: d.manifest.model_dump(mode="json") for a, d in activations.items()},
            "dataset": snapshot.content_fingerprint,
            "prompts": prompts,
            "selection": selection,
            "atwu_reference": atwu_reference,
            "validation_prompts": full_prompts,
            "validation_selection": validation_selection,
            "validation_atwu_reference": validation_atwu_reference,
        }
    )
    prompts = _canonical_identity(prompts)
    full_prompts = _canonical_identity(full_prompts)
    return config, {
        "identity": identity,
        "fingerprint": fingerprint(identity),
        "prompts": prompts,
        "atwu_reference": atwu_reference,
        "validation_prompts": full_prompts,
        "validation_selection": validation_selection,
        "validation_atwu_reference": validation_atwu_reference,
    }


def resolve_method(config, params):
    resolved = OmegaConf.create(config.method.model_dump(mode="json"))
    for name, parameter in config.search_space.items():
        value = materialize_parameter_value(parameter, params[name], tuple(config.attributes))
        OmegaConf.update(resolved, parameter["target"].removeprefix("method."), value, merge=False)
    raw = OmegaConf.to_container(resolved, resolve=True)
    if config.method.handler == "spillover_caa":
        request = raw["request"]
        controls = config.fitting_attribute_ids
        control_set = set(controls)
        preferences = request.get("preferences", {})
        if inactive := preferences.keys() - config.attributes.keys():
            raise ValueError(
                f"spillover_caa preferences must be active attributes: {sorted(inactive)}"
            )
        if unknown := preferences.keys() - control_set:
            raise ValueError(
                f"preferences reference attributes outside the control basis: {sorted(unknown)}"
            )
        site_ids = request.get("site_ids", {})
        if unknown := site_ids.keys() - control_set:
            raise ValueError(
                f"site_ids reference attributes outside the control basis: {sorted(unknown)}"
            )
        placements = {tuple(sites) for sites in site_ids.values()}
        if len(placements) != 1 or any(len(sites) != 1 for sites in placements):
            raise ValueError(
                "spillover_caa calibration requires one shared site for the control basis"
            )
        shared_site = next(iter(placements))
        request["site_ids"] = {attribute: list(shared_site) for attribute in controls}
    return MethodConfig.model_validate(raw)


def _fit_identity(config, prepared, method, trial_number):
    """Identify exactly the inputs that can affect a fitted artifact."""
    prototype = create_method(method)
    prototype.parse_request(method.request)
    fitting = {
        "model": config.model.model_dump(mode="json"),
        "activations": prepared["identity"]["activations"],
        "method": method.handler,
        "args": method.args,
        "seed": config.fit_seed,
    }
    if not prototype.fit_reusable:
        fitting.update(study=prepared["fingerprint"], trial=trial_number, request=method.request)
    return fingerprint(fitting)


@contextmanager
def interruption_handler():
    def interrupt(*_):
        raise KeyboardInterrupt("coordinator received SIGTERM")

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def run_command(command: list[str], log_path: Path) -> None:
    """Stream a stage to the terminal and its append-only log."""
    with (
        log_path.open("a", encoding="utf-8", buffering=1) as log,
        subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
        ) as process,
    ):
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            returncode = process.wait()
        except BaseException:
            # Stop both uv and its Python child when the coordinator is interrupted.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)


def run_evaluation_stage(command: list[str], config_path: Path, log_path: Path) -> None:
    """Run ``command``'s evaluation in this process, saving its interpreter start-up.

    It parses the stage YAML as the CLI does, writes the same lines to the stage log
    (also echoed by the coordinator's own handlers), and fails like ``run_command``.
    """
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger()
    loggers = [root, *map(logging.getLogger, _QUIET_STAGE_LOGGERS)]
    levels = [logger.level for logger in loggers]
    # The CLI's `hydra/job_logging=stdout`: INFO, with the HTTP client loggers at WARNING.
    root.setLevel(logging.INFO)
    for logger in loggers[1:]:
        logger.setLevel(logging.WARNING)
    root.addHandler(handler)
    try:
        summary = evaluate.run(evaluate.resolve_config(OmegaConf.load(config_path)))
        LOGGER.info("%s", json.dumps(summary, indent=2))
    except Exception as exc:
        LOGGER.exception("Evaluation stage failed")
        # Callers retry failed stages by this error type, exactly as for a subprocess.
        raise subprocess.CalledProcessError(1, command) from exc
    finally:
        root.removeHandler(handler)
        handler.close()
        for logger, level in zip(loggers, levels, strict=True):
            logger.setLevel(level)


class Coordinator:
    def __init__(self, config, prepared, engine):
        self.config, self.prepared, self.engine = config, prepared, engine
        self.root = config.output.resolve()
        self.criterion = create_criterion(config.objective.criterion)
        self._vllm_worker = None

    def _native_worker(self) -> ModelWorker:
        """One vLLM engine for the baseline, references, every trial and validation."""
        if self._vllm_worker is None:
            self._vllm_worker = generation_worker(
                self.config.model,
                self.config.generation,
                steering_profile=self.config.steering_profile,
                method=self.config.method,
                max_attributes=len(self.config.attributes),
            )
        return self._vllm_worker

    def close(self) -> None:
        if self._vllm_worker is not None:
            self._vllm_worker.close()
            self._vllm_worker = None

    def stage(
        self,
        stage,
        path: Path,
        identity: str,
        config: FitConfig | GenerateConfig | EvaluateConfig,
    ):
        if valid_directory(path, identity):
            LOGGER.info("Reusing %s: %s", stage, path)
            return path
        temporary = path.with_name(f".{path.name}.pending-{os.getpid()}")
        shutil.rmtree(temporary, ignore_errors=True)
        config_path = path.with_suffix(".yaml")
        if isinstance(config, GenerateConfig) and config.steering_profile is None:
            config = config.model_copy(update={"steering_profile": self.config.steering_profile})
        resolved = config.model_copy(update={"output": temporary}).model_dump(mode="json")
        atomic_bytes(config_path, yaml.safe_dump(resolved, sort_keys=False).encode())
        module = {
            "fit": "fit",
            "baseline": "generation",
            "reference": "generation",
            "generate": "generation",
            "evaluate": "evaluate",
        }[stage]
        command = [
            "uv",
            "run",
            "--no-sync",
            "python",
            "-u",
            "-m",
            f"multisteer.{module}",
            "--config-path",
            str(config_path.parent),
            "--config-name",
            config_path.stem,
            f"hydra.run.dir={config_path.parent}",
            "hydra.output_subdir=null",
            "hydra.job.chdir=false",
            "hydra/job_logging=stdout",
            *(
                f"++hydra.job_logging.loggers.{logger}.level=WARNING"
                for logger in _QUIET_STAGE_LOGGERS
            ),
        ]
        self.engine.checkpoint("stage_started", stage=stage, path=str(path))
        log_path = path.with_suffix(".log")
        LOGGER.info("Running %s; log: %s", stage, log_path)
        started = time.monotonic()
        try:
            if isinstance(config, GenerateConfig):
                self._native_worker().generate(config_path, log_path)
            elif isinstance(config, EvaluateConfig):
                # Response-only evaluation runs in this process.
                run_evaluation_stage(command, config_path, log_path)
            else:
                run_command(command, log_path)
            commit_directory(temporary, identity)
            shutil.rmtree(path, ignore_errors=True)
            os.replace(temporary, path)
            fsync_directory(path.parent)
            LOGGER.info("%s completed in %.1fs: %s", stage, time.monotonic() - started, path)
        except KeyboardInterrupt:
            LOGGER.warning(
                "%s interrupted after %.1fs; log: %s", stage, time.monotonic() - started, log_path
            )
            raise
        except Exception as exc:
            LOGGER.error(
                "%s failed after %.1fs: %s; log: %s",
                stage,
                time.monotonic() - started,
                exc,
                log_path,
            )
            raise
        finally:
            if self.config.cleanup.enabled and not self.config.cleanup.retain_failed_scratch:
                shutil.rmtree(temporary, ignore_errors=True)
        return path

    def _evaluate_atwu(self, generation: Path, path: Path, identity: str, reference: str):
        """Run only the deterministic metric needed to reject ATWU failures."""
        config = self.config
        atwu_metric = config.feasibility.atwu.metric
        evaluation = config.evaluation.model_copy(
            update={"metrics": {atwu_metric: config.evaluation.metrics[atwu_metric]}}
        )
        precheck_id = fingerprint(
            {"generation": identity, "evaluation": evaluation.model_dump(mode="json")}
        )
        self.stage(
            "evaluate",
            path,
            precheck_id,
            EvaluateConfig(
                input=generation / "responses.json",
                output=path,
                catalog=config.catalog,
                evaluation=evaluation,
                attributes=config.attributes,
                mast=config.mast,
                llm_api={},
                judge_cache=config.judge_cache,
                runtime=None,
            ),
        )
        report = EvaluationReport.model_validate(read_json(path / "report.json"))
        responses = EvaluationInput.model_validate(read_json(generation / "responses.json"))
        result = evaluate_atwu_feasibility(
            report,
            responses,
            config.feasibility.atwu,
            candidate_condition_id=config.objective.condition_id,
            reference_condition_id=reference,
        )
        atomic_json(path / "feasibility.json", result.model_dump(mode="json"))
        return result, responses

    def trial(self, number, params, baseline):
        config = self.config
        method = resolve_method(config, params)
        fit_id = _fit_identity(config, self.prepared, method, number)
        reusable = create_method(method).fit_reusable
        fit_path = (
            config.fit_cache.resolve() / fit_id if reusable else self.root / "fitted" / fit_id
        )
        directory = self.root / "trials" / f"{number:05d}"
        state = self.engine.state(number)
        state["execution"] += 1
        state["fit"] = {"path": str(fit_path), "identity": fit_id}
        self.engine.save(state, "execution", execution=state["execution"])
        atomic_json(directory / "parameters.json", params)
        resolved = {**config.model_dump(mode="json"), "method": method.model_dump(mode="json")}
        atomic_bytes(directory / "config.yaml", yaml.safe_dump(resolved, sort_keys=False).encode())
        fit_config = FitConfig(
            model=config.model,
            method=method,
            activation_reports=config.activation_reports,
            attribute_ids=_fit_attribute_ids(config),
            output=fit_path,
            seed=config.fit_seed,
        )
        if reusable:
            with artifact_lock(fit_path):
                # Recheck completion after acquiring the cross-study lock: another
                # coordinator may have published this exact fit while we waited.
                self.stage("fit", fit_path, fit_id, fit_config)
        else:
            self.stage("fit", fit_path, fit_id, fit_config)
        generation_id = fingerprint(
            {
                "study": self.prepared["fingerprint"],
                "fit": fit_id,
                "request": method.request,
            }
        )
        generation = self.stage(
            "generate",
            directory / "generation",
            generation_id,
            GenerateConfig(
                model=config.model,
                method=method,
                artifact=fit_path,
                prompts=self.root / "prompts.json",
                output=directory / "generation",
                generation=config.generation,
                baseline=baseline / "responses.json",
                condition=Condition(
                    id=config.objective.condition_id, targeted_attributes=tuple(config.attributes)
                ),
                metadata={
                    "study_identity": self.prepared["fingerprint"],
                    "method": resolved["method"],
                    "mast": config.mast,
                    "selection": self.prepared["identity"]["selection"],
                },
            ),
        )
        reference_condition = (
            config.feasibility.atwu.prompted_condition_id
            if self.prepared["atwu_reference"] is not None
            else config.evaluation.baseline_id
        )
        while state["eval_failures"] < config.recovery.eval_max_attempts:
            evaluation = directory / "evaluations" / f"{state.get('evaluation_index', 0):03d}"
            LOGGER.info(
                "Trial %s: evaluation attempt %s/%s",
                number,
                state["eval_failures"] + 1,
                config.recovery.eval_max_attempts,
            )
            try:
                prechecked = None
                if config.feasibility.skip_infeasible_judging:
                    prechecked, responses = self._evaluate_atwu(
                        generation,
                        directory / "feasibility",
                        generation_id,
                        reference_condition,
                    )
                    if not prechecked.feasible:
                        feasibility = prechecked
                        constraints = [normalized_violation(feasibility)]
                        self.engine.outcome(
                            number,
                            "COMPLETE",
                            0.0,
                            constraints=tuple(constraints),
                            params=params,
                            method=resolved["method"],
                            fit_path=str(fit_path),
                            fit_identity=fit_id,
                            evaluation=str(directory / "feasibility"),
                            objective=None,
                            feasibility=feasibility.model_dump(mode="json"),
                            judged=False,
                            unscored_reason="atwu_infeasible",
                        )
                        LOGGER.info(
                            "Trial %s complete without attribute judging: ATWU ratio=%.4f "
                            "(infeasible)",
                            number,
                            feasibility.ratio,
                        )
                        return
                self.stage(
                    "evaluate",
                    evaluation,
                    generation_id,
                    EvaluateConfig(
                        input=generation / "responses.json",
                        output=evaluation,
                        catalog=config.catalog,
                        evaluation=config.evaluation,
                        attributes=config.attributes,
                        mast=config.mast,
                        llm_api=config.llm_api,
                        judge_cache=config.judge_cache,
                    ),
                )
                report = EvaluationReport.model_validate(read_json(evaluation / "report.json"))
                responses = EvaluationInput.model_validate(read_json(generation / "responses.json"))
                result = evaluate_objective(report, config.objective, self.criterion, responses)
                atwu_feasibility = evaluate_atwu_feasibility(
                    report,
                    responses,
                    config.feasibility.atwu,
                    candidate_condition_id=config.objective.condition_id,
                    reference_condition_id=reference_condition,
                )
                if prechecked is not None and atwu_feasibility != prechecked:
                    raise ObjectiveError("ATWU precheck disagrees with full evaluation")
                feasibility = atwu_feasibility
                constraints = [normalized_violation(atwu_feasibility)]
                atomic_json(evaluation / "objective.json", result.model_dump(mode="json"))
                atomic_json(evaluation / "feasibility.json", feasibility.model_dump(mode="json"))
                self.engine.outcome(
                    number,
                    "COMPLETE",
                    result.criterion.value,
                    constraints=tuple(constraints),
                    params=params,
                    method=resolved["method"],
                    fit_path=str(fit_path),
                    fit_identity=fit_id,
                    evaluation=str(evaluation),
                    objective=result.model_dump(mode="json"),
                    feasibility=feasibility.model_dump(mode="json"),
                    judged=True,
                )
                LOGGER.info(
                    "Trial %s complete: inputs=%s; score=%.6g; ATWU ratio=%.4f (%s)",
                    number,
                    result.inputs,
                    result.criterion.value,
                    feasibility.ratio,
                    "feasible" if feasibility.feasible else "infeasible",
                )
                LOGGER.info(
                    "Trial %s objective breakdown: %s",
                    number,
                    json.dumps(result.criterion.details, allow_nan=False),
                )
                return
            except (subprocess.CalledProcessError, ObjectiveError) as exc:
                state["eval_failures"] += 1
                state["evaluation_index"] = state.get("evaluation_index", 0) + 1
                self.engine.save(state, "evaluation_failed", error=str(exc))
                LOGGER.warning(
                    "Trial %s: evaluation attempt %s/%s failed: %s",
                    number,
                    state["eval_failures"],
                    config.recovery.eval_max_attempts,
                    exc,
                )
                if state["eval_failures"] < config.recovery.eval_max_attempts:
                    LOGGER.info("Retrying evaluation in %ss", config.recovery.eval_retry_delay_s)
                    time.sleep(config.recovery.eval_retry_delay_s)
        raise ObjectiveError("evaluation retry allowance exhausted")

    def _validation_generation_config(self):
        return self.config.generation.model_copy(
            update={
                "max_prompts_per_attribute_set": (
                    self.config.final_validation.max_prompts_per_attribute_set
                )
            }
        )

    def _prepare_validation_controls(self):
        """Generate the shared full-panel baseline and optional ATWU reference."""
        config = self.config
        root = self.root / "validation"
        panel_id = fingerprint(
            {
                "study": self.prepared["fingerprint"],
                "prompts": self.prepared["validation_prompts"],
                "selection": self.prepared["validation_selection"],
            }
        )
        generation_config = self._validation_generation_config()
        baseline = self.stage(
            "baseline",
            root / "baseline",
            panel_id,
            GenerateConfig(
                model=config.model,
                prompts=root / "prompts.json",
                output=root / "baseline",
                condition=Condition(id=config.evaluation.baseline_id),
                generation=generation_config,
                metadata={
                    "study_identity": self.prepared["fingerprint"],
                    "method": None,
                    "mast": config.mast,
                    "selection": self.prepared["validation_selection"],
                    "panel": "final_validation",
                },
            ),
        )
        controls = baseline
        reference = self.prepared["validation_atwu_reference"]
        if reference is not None:
            controls = self.stage(
                "reference",
                root / "positive_instruction_reference",
                panel_id,
                GenerateConfig(
                    model=config.model,
                    prompts=root / "prompts.json",
                    output=root / "positive_instruction_reference",
                    baseline=baseline / "responses.json",
                    condition=Condition(
                        id=reference["condition_id"],
                        targeted_attributes=tuple(config.attributes),
                        metadata={
                            "control": "positive_instruction",
                            "instruction_seed": reference["instruction_seed"],
                        },
                    ),
                    generation=generation_config,
                    attribute_system_instructions=reference["instructions_by_attribute"],
                    metadata={
                        "study_identity": self.prepared["fingerprint"],
                        "method": None,
                        "mast": config.mast,
                        "selection": self.prepared["validation_selection"],
                        "control": "positive_instruction",
                        "panel": "final_validation",
                    },
                ),
            )
        return controls, panel_id

    def _validate_candidate(self, trial, controls: Path, panel_id: str):
        """Fully score one search finalist on the frozen validation panel."""
        config = self.config
        search = self.engine.state(trial.number)["outcome"]["details"]
        directory = self.root / "validation" / "trials" / f"{trial.number:05d}"
        candidate_id = fingerprint(
            {
                "panel": panel_id,
                "trial": trial.number,
                "params": trial.params,
                "fit": search["fit_identity"],
                "method": search["method"],
            }
        )
        if valid_directory(directory, candidate_id):
            return read_json(directory / "result.json")
        method = MethodConfig.model_validate(search["method"])
        fit_path = Path(search["fit_path"])
        if not valid_directory(fit_path, search["fit_identity"]):
            raise RecoveryError(f"finalist {trial.number} fitted artifact is missing")
        generation_id = fingerprint(
            {
                "candidate": candidate_id,
                "request": method.request,
            }
        )
        generation = self.stage(
            "generate",
            directory / "generation",
            generation_id,
            GenerateConfig(
                model=config.model,
                method=method,
                artifact=fit_path,
                prompts=self.root / "validation" / "prompts.json",
                output=directory / "generation",
                generation=self._validation_generation_config(),
                baseline=controls / "responses.json",
                condition=Condition(
                    id=config.objective.condition_id,
                    targeted_attributes=tuple(config.attributes),
                ),
                metadata={
                    "study_identity": self.prepared["fingerprint"],
                    "method": search["method"],
                    "mast": config.mast,
                    "selection": self.prepared["validation_selection"],
                    "panel": "final_validation",
                    "search_trial": trial.number,
                },
            ),
        )
        reference_condition = (
            config.feasibility.atwu.prompted_condition_id
            if self.prepared["validation_atwu_reference"] is not None
            else config.evaluation.baseline_id
        )
        prechecked = None
        if config.feasibility.skip_infeasible_judging:
            prechecked, responses = self._evaluate_atwu(
                generation, directory / "feasibility", generation_id, reference_condition
            )
            if not prechecked.feasible:
                result = {
                    "trial": trial.number,
                    "search_score": trial.value,
                    "target_score": None,
                    "judged": False,
                    "unscored_reason": "atwu_infeasible",
                    "objective": None,
                    "feasibility": prechecked.model_dump(mode="json"),
                    "evaluation": str(directory / "feasibility"),
                    "responses": str(generation / "responses.json"),
                }
                atomic_json(directory / "result.json", result)
                commit_directory(directory, candidate_id)
                return result
        responses = EvaluationInput.model_validate(read_json(generation / "responses.json"))
        attempts = config.recovery.eval_max_attempts
        for attempt in range(attempts):
            # Like search trials, an incomplete evaluation (e.g. judge outage) is retried in
            # a fresh directory instead of being reused on every resume.
            target = directory / ("evaluation" if attempt == 0 else f"evaluation-{attempt}")
            evaluation = self.stage(
                "evaluate",
                target,
                fingerprint(
                    {
                        "generation": generation_id,
                        "evaluation": config.evaluation.model_dump(mode="json"),
                    }
                ),
                EvaluateConfig(
                    input=generation / "responses.json",
                    output=target,
                    catalog=config.catalog,
                    evaluation=config.evaluation,
                    attributes=config.attributes,
                    mast=config.mast,
                    llm_api=config.llm_api,
                    judge_cache=config.judge_cache,
                ),
            )
            report = EvaluationReport.model_validate(read_json(evaluation / "report.json"))
            try:
                objective = evaluate_objective(report, config.objective, self.criterion, responses)
                break
            except ObjectiveError as exc:
                if attempt + 1 == attempts:
                    raise
                LOGGER.warning(
                    "Validation of trial %s: evaluation attempt %s/%s failed: %s",
                    trial.number,
                    attempt + 1,
                    attempts,
                    exc,
                )
                time.sleep(config.recovery.eval_retry_delay_s)
        atwu = evaluate_atwu_feasibility(
            report,
            responses,
            config.feasibility.atwu,
            candidate_condition_id=config.objective.condition_id,
            reference_condition_id=reference_condition,
        )
        if prechecked is not None and atwu != prechecked:
            raise ObjectiveError("validation ATWU precheck disagrees with full evaluation")
        feasibility = atwu
        atomic_json(evaluation / "objective.json", objective.model_dump(mode="json"))
        atomic_json(evaluation / "feasibility.json", feasibility.model_dump(mode="json"))
        result = {
            "trial": trial.number,
            "search_score": trial.value,
            "target_score": objective.criterion.value,
            "judged": True,
            "objective": objective.model_dump(mode="json"),
            "feasibility": feasibility.model_dump(mode="json"),
            "evaluation": str(evaluation),
            "responses": str(generation / "responses.json"),
        }
        atomic_json(directory / "result.json", result)
        commit_directory(directory, candidate_id)
        return result

    def validate_finalists(self):
        """Run the post-search full-panel gate and persist an idempotent result set."""
        if not self.config.final_validation.enabled:
            return []
        finalists = self.completed(feasible_only=True, judged_only=True)[
            : self.config.final_validation.top_k
        ]
        root = self.root / "validation"
        validation_id = fingerprint(
            {
                "study": self.prepared["fingerprint"],
                "trials": [trial.number for trial in finalists],
                "config": self.config.final_validation.model_dump(mode="json"),
            }
        )
        if valid_directory(root, validation_id):
            return read_json(root / "results.json")
        if finalists:
            controls, panel_id = self._prepare_validation_controls()
            results = [self._validate_candidate(trial, controls, panel_id) for trial in finalists]
        else:
            results = []
        atomic_json(root / "results.json", results)
        commit_directory(root, validation_id)
        self.engine.checkpoint(
            "final_validation_complete", trials=[trial.number for trial in finalists]
        )
        return results

    def completed(self, *, feasible_only=False, judged_only=False):
        trials = (t for t in self.engine.study.trials if t.state.name == "COMPLETE")
        if feasible_only:
            trials = (
                trial
                for trial in trials
                if self.engine.state(trial.number)["outcome"]["details"].get(
                    "feasibility", {"feasible": True}
                )["feasible"]
            )
        if judged_only:
            trials = (
                trial
                for trial in trials
                if self.engine.state(trial.number)["outcome"]["details"].get("judged", True)
            )
        return sorted(
            trials,
            key=lambda t: t.value,
            reverse=self.config.objective.direction == "maximize",
        )

    def _publish_best(self, best, value, details):
        if not valid_directory(Path(details["fit_path"]), details["fit_identity"]):
            raise RecoveryError("best fitted artifact is missing")
        atomic_json(self.root / "best.json", {"trial": best.number, "value": value, **details})
        atomic_bytes(
            self.root / "best_request.yaml", yaml.safe_dump(details["method"]["request"]).encode()
        )
        replay = self.config.model_dump(mode="json")
        replay.update(method=details["method"], output=str(self.root / "reproduce-best"))
        replay["study"].update(
            name=self.config.study.name + "_best",
            storage=None,
            n_trials=1,
            max_failed_trials=1,
            initial_trials=[best.params],
        )
        if self.config.final_validation.enabled:
            replay["generation"]["max_prompts_per_attribute_set"] = (
                self.config.final_validation.max_prompts_per_attribute_set
            )
            replay["final_validation"]["enabled"] = False
        for name, parameter in best.params.items():
            distribution = replay["search_space"][name]["distribution"]
            if "choices" in distribution:
                distribution["choices"] = [parameter]
            else:
                distribution.update(low=parameter, high=parameter)
        atomic_bytes(
            self.root / "best_config.yaml", yaml.safe_dump(replay, sort_keys=False).encode()
        )

    def publish(self):
        frame = self.engine.study.trials_dataframe(attrs=("number", "value", "state", "params"))
        feasibility = {
            trial.number: self.engine.state(trial.number)["outcome"]["details"].get("feasibility")
            for trial in self.engine.study.trials
            if trial.state.name == "COMPLETE"
        }
        if "number" in frame:
            frame["feasible"] = frame["number"].map(
                lambda number: (
                    feasibility[int(number)]["feasible"] if int(number) in feasibility else None
                )
            )
            frame["atwu_ratio"] = frame["number"].map(
                lambda number: (
                    feasibility[int(number)]["ratio"] if int(number) in feasibility else None
                )
            )
            frame["judged"] = frame["number"].map(
                lambda number: (
                    self.engine.state(int(number))["outcome"]["details"].get("judged", True)
                    if int(number) in feasibility
                    else None
                )
            )
        atomic_bytes(self.root / "trials.csv", frame.to_csv(index=False).encode())
        complete = self.completed()
        validation_results = {}
        validation_root = self.root / "validation"
        if (validation_root / ".complete.json").is_file() and (
            validation_root / "results.json"
        ).is_file():
            validation_results = {
                row["trial"]: row for row in read_json(validation_root / "results.json")
            }
        candidates = []
        for trial in complete:
            details = self.engine.state(trial.number)["outcome"]["details"]
            judged = details.get("judged", True)
            candidates.append(
                {
                    "trial": trial.number,
                    "target_score": trial.value if judged else None,
                    "judged": judged,
                    "feasible": details["feasibility"]["feasible"],
                    "atwu": details["feasibility"],
                    "params": trial.params,
                    "method": details["method"],
                    "fit_path": details["fit_path"],
                    "fit_identity": details["fit_identity"],
                    "responses": str(
                        self.root
                        / "trials"
                        / f"{trial.number:05d}"
                        / "generation"
                        / "responses.json"
                    ),
                    "calibration_evaluation": details["evaluation"],
                    "validation": validation_results.get(trial.number),
                }
            )
        atomic_json(
            self.root / "candidates.json",
            [row for row in candidates if row["feasible"]]
            + [row for row in candidates if not row["feasible"]],
        )
        if not complete:
            return
        if self.config.final_validation.enabled:
            if not validation_results and not (validation_root / ".complete.json").is_file():
                return
            eligible = [
                row
                for row in validation_results.values()
                if row["judged"] and row["feasibility"]["feasible"]
            ]
            if not eligible:
                return
            selected = sorted(
                eligible,
                key=lambda row: row["target_score"],
                reverse=self.config.objective.direction == "maximize",
            )[0]
            best = self.engine.study.trials[selected["trial"]]
            search = self.engine.state(best.number)["outcome"]["details"]
            details = {
                **search,
                "search_evaluation": search["evaluation"],
                "search_objective": search["objective"],
                "evaluation": selected["evaluation"],
                "objective": selected["objective"],
                "feasibility": selected["feasibility"],
                "judged": True,
                "validation": selected,
            }
            self._publish_best(best, selected["target_score"], details)
            return
        feasible = self.completed(feasible_only=True)
        if not feasible:
            return
        best = feasible[0]
        details = self.engine.state(best.number)["outcome"]["details"]
        self._publish_best(best, best.value, details)

    def cleanup(self):
        policy = self.config.cleanup
        if not policy.enabled:
            return
        completed = self.completed()
        feasible = self.completed(feasible_only=True)
        ranked = feasible or completed
        retained = (
            completed
            if policy.keep == "all"
            else ranked[: policy.top_k if policy.keep == "top_k" else 1]
        )
        if self.config.final_validation.enabled:
            retained_numbers = {trial.number for trial in retained}
            retained.extend(
                trial
                for trial in self.completed(feasible_only=True, judged_only=True)[
                    : self.config.final_validation.top_k
                ]
                if trial.number not in retained_numbers
            )
        protected, candidates = set(), set()
        for trial in self.engine.study.trials:
            fit = self.engine.state(trial.number).get("fit")
            if fit:
                path = Path(fit["path"])
                candidates.add(path)
                if not trial.state.is_finished() or trial in retained:
                    protected.add(path)
            if trial.state.is_finished() and not policy.retain_failed_scratch:
                for scratch in (self.root / "trials" / f"{trial.number:05d}").rglob("*.pending-*"):
                    shutil.rmtree(scratch)
        if policy.keep != "all":
            for path in candidates - protected:
                # Shared reusable fits belong to the cache, not to this study's
                # retention policy. Only evict study-local, non-reusable fits.
                if path.parent != self.root / "fitted":
                    continue
                self.engine.checkpoint("evict_fit", path=str(path))
                shutil.rmtree(path, ignore_errors=True)
        if not policy.retain_failed_scratch:
            for scratch in (self.root / "fitted").glob("*.pending-*"):
                shutil.rmtree(scratch)

    def execute(self):
        started = time.monotonic()
        self.publish()
        complete, failed = self.engine.counts()
        LOGGER.info(
            "Study %s: %s/%s complete; %s failed; failure threshold=%s after %s terminal "
            "outcomes; attributes=%s; criterion=%s (%s); %s prompts; output: %s",
            self.config.study.name,
            complete,
            self.config.study.n_trials,
            failed,
            self.config.study.failed_trial_limit,
            self.config.study.n_trials,
            list(self.config.attributes),
            self.config.objective.criterion.handler,
            self.config.objective.direction,
            len(self.prepared["prompts"]),
            self.root,
        )
        baseline = self.root / "baseline"
        while True:
            complete, failed = self.engine.counts()
            if self.config.study.reached_stopping_limit(complete, failed):
                break
            self.stage(
                "baseline",
                baseline,
                self.prepared["fingerprint"],
                GenerateConfig(
                    model=self.config.model,
                    prompts=self.root / "prompts.json",
                    output=baseline,
                    condition=Condition(id=self.config.evaluation.baseline_id),
                    generation=self.config.generation,
                    metadata={
                        "study_identity": self.prepared["fingerprint"],
                        "method": None,
                        "mast": self.config.mast,
                        "selection": self.prepared["identity"]["selection"],
                    },
                ),
            )
            controls = baseline
            reference = self.prepared["atwu_reference"]
            if reference is not None:
                controls = self.stage(
                    "reference",
                    self.root / "positive_instruction_reference",
                    self.prepared["fingerprint"],
                    GenerateConfig(
                        model=self.config.model,
                        prompts=self.root / "prompts.json",
                        output=self.root / "positive_instruction_reference",
                        baseline=baseline / "responses.json",
                        condition=Condition(
                            id=reference["condition_id"],
                            targeted_attributes=tuple(self.config.attributes),
                            metadata={
                                "control": "positive_instruction",
                                "instruction_seed": reference["instruction_seed"],
                            },
                        ),
                        generation=self.config.generation,
                        attribute_system_instructions=reference["instructions_by_attribute"],
                        metadata={
                            "study_identity": self.prepared["fingerprint"],
                            "method": None,
                            "mast": self.config.mast,
                            "selection": self.prepared["identity"]["selection"],
                            "control": "positive_instruction",
                        },
                    ),
                )
            number, params = self.engine.ask()
            LOGGER.info(
                "Trial %s (attempt %s/%s): %s",
                number,
                self.engine.state(number)["failures"] + 1,
                self.config.recovery.trial_max_attempts,
                params,
            )
            try:
                self.trial(number, params, controls)
            except (subprocess.CalledProcessError, ObjectiveError) as exc:
                self.engine.fail_attempt(number, str(exc), self.config.recovery.trial_max_attempts)
                state = self.engine.state(number)
                LOGGER.warning(
                    "Trial %s: attempt %s/%s failed: %s; %s",
                    number,
                    state["failures"],
                    self.config.recovery.trial_max_attempts,
                    exc,
                    "marked FAIL" if state["outcome"] else "retrying same parameters",
                )
            self.publish()
            self.cleanup()
            complete, failed = self.engine.counts()
            best_trials = self.completed(feasible_only=True)
            best = best_trials[0] if best_trials else None
            LOGGER.info(
                "Progress: %s/%s complete; %s failed; best=%s (trial %s)",
                complete,
                self.config.study.n_trials,
                failed,
                best.value if best else None,
                best.number if best else None,
            )
        validation = self.validate_finalists()
        self.publish()
        self.cleanup()
        status = "complete" if complete >= self.config.study.n_trials else "failure_limit"
        best_payload = (
            read_json(self.root / "best.json") if (self.root / "best.json").is_file() else None
        )
        LOGGER.info(
            "Study %s finished (%s) in %.1fs: %s complete; %s failed; "
            "best=%s (trial %s); output: %s",
            self.config.study.name,
            status,
            time.monotonic() - started,
            complete,
            failed,
            best_payload["value"] if best_payload else None,
            best_payload["trial"] if best_payload else None,
            self.root,
        )
        return {
            "output": str(self.root),
            "complete": complete,
            "failed": failed,
            "feasible": len(self.completed(feasible_only=True)),
            "validated": len(validation),
            "validation_feasible": sum(
                row["judged"] and row["feasibility"]["feasible"] for row in validation
            ),
            "status": status,
        }


def run(config, *, prepare_fn=prepare):
    LOGGER.info("Preparing calibration study %s", config.study.name)
    config, prepared = prepare_fn(config)
    if config.dry_run:
        return {
            "dry_run": True,
            "fingerprint": prepared["fingerprint"],
            "prompts": len(prepared["prompts"]),
            "validation_prompts": len(prepared["validation_prompts"]),
            "attributes": list(config.attributes),
            "metrics": list(config.evaluation.metrics),
        }
    root = config.output.resolve()
    with (
        study_lock(root / ".coordinator.lock"),
        study_lock(lock_path(root, config.study)),
        interruption_handler(),
    ):
        manifest = root / "manifest.json"
        if manifest.exists():
            saved = read_json(manifest)
            if saved["fingerprint"] != prepared["fingerprint"]:
                if _canonical_identity(saved["identity"]) != _canonical_identity(
                    prepared["identity"]
                ):
                    raise RecoveryError("experiment identity changed; use a new study/output")
                # Before set-valued fields had canonical serializers, Python hash
                # randomization could permute scientifically unordered arrays between
                # processes. Preserve the original fingerprint so the durable Optuna
                # and stage identities remain valid for a semantically identical resume.
                LOGGER.warning("Resuming legacy study with noncanonical set ordering: %s", root)
                prepared = saved
        atomic_json(manifest, prepared)
        atomic_json(root / "prompts.json", prepared["prompts"])
        atomic_json(root / "validation" / "prompts.json", prepared["validation_prompts"])
        atomic_json(root / "config.json", config.model_dump(mode="json"))
        engine = DurableStudy(
            root,
            config.study,
            config.objective.direction,
            config.search_space,
            prepared["fingerprint"],
        )
        coordinator = Coordinator(config, prepared, engine)
        try:
            return coordinator.execute()
        except KeyboardInterrupt:
            LOGGER.warning("Study interrupted; resume with the same command. Output: %s", root)
            raise
        finally:
            coordinator.close()
            # A signal may interrupt a sampler update; resume the last committed checkpoint.
            engine.close()


@hydra.main(version_base=None, config_path="../configs", config_name="calibrate")
def main(cfg: DictConfig):
    print(json.dumps(run(resolve_config(cfg)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
