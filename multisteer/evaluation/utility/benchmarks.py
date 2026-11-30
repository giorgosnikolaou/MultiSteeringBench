"""Generative utility benchmarks: lm-eval task definitions, answered by our own generation.

lm-eval builds each zero-shot request and scores the answer; the responses in between
come from multisteer's generation stage. With lm-eval's chat templating off, a request's
context is only the question text, so the vLLM worker renders it with the model's chat
template and system prompt exactly as it renders benchmark prompts, under the same
steering, instructions and decoding settings.

Each condition generates all of its samples once; lm-eval then scores one sample per pass.
"""

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM

from multisteer.data.datasets.models import AffordanceRecord
from multisteer.evaluation.models import ResponseRecord
from multisteer.evaluation.utility.extraction import UNPARSED

TASKS_DIR = Path(__file__).with_name("tasks")
BENCHMARK_TASKS: dict[str, str] = {
    "gsm8k_platinum": "multisteer_gsm8k_platinum",
    "mmlu_redux": "multisteer_mmlu_redux",
}
SCORE_METRIC = "exact_match"

type Generate = Callable[[Sequence[AffordanceRecord]], Sequence[ResponseRecord]]


class ConditionResponses:
    """Generate every sample for one condition once; serve one sample per scoring pass."""

    def __init__(self, generate: Generate) -> None:
        self.generate = generate
        self.records: dict[tuple[str, int], ResponseRecord] = {}
        self.prompt_ids: frozenset[str] | None = None

    def get(self, prompts: Sequence[AffordanceRecord], sample_id: int) -> list[ResponseRecord]:
        ids = [prompt.prompt_id for prompt in prompts]
        if self.prompt_ids is None:
            for record in self.generate(prompts):
                self.records[record.key] = record
            self.prompt_ids = frozenset(ids)
        elif frozenset(ids) != self.prompt_ids:
            raise ValueError("lm-eval requested a different question set for this condition")
        missing = [prompt_id for prompt_id in ids if (prompt_id, sample_id) not in self.records]
        if missing:
            raise ValueError(f"sample {sample_id} is missing for {len(missing)} questions")
        return [self.records[(prompt_id, sample_id)] for prompt_id in ids]


class WorkerLM(LM):
    """An lm-eval model that answers generate_until requests from ConditionResponses."""

    def __init__(self) -> None:
        super().__init__()
        self.source: ConditionResponses | None = None
        self.sample_id = 0
        self.doc_ids: Sequence[int] | None = None

    def prompt(self, request: Instance) -> AffordanceRecord:
        context, _ = request.args  # generation kwargs are ignored: multisteer decides decoding
        if request.doc_id is None or request.task_name is None:
            raise ValueError("lm-eval request lacks task metadata")
        doc_id = self.doc_ids[request.doc_id] if self.doc_ids is not None else request.doc_id
        return AffordanceRecord(
            prompt_id=f"{request.task_name}:{doc_id}",
            prompt=context,
            domain=request.task_name,
            affordances=frozenset(),
        )

    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[str]:
        if self.source is None:
            raise RuntimeError("no condition is being served")
        prompts = [self.prompt(request) for request in requests]
        if len({prompt.prompt_id for prompt in prompts}) != len(prompts):
            raise ValueError("expected one request per question; samples replace repeats")
        return [record.response for record in self.source.get(prompts, self.sample_id)]

    def loglikelihood(self, requests: list[Instance], disable_tqdm: bool = False) -> Any:
        raise NotImplementedError("utility benchmarks are generative")

    def loglikelihood_rolling(self, requests: list[Instance], disable_tqdm: bool = False) -> Any:
        raise NotImplementedError("utility benchmarks are generative")


@dataclass(frozen=True)
class BenchmarkResult:
    benchmark: str
    task: str
    doc_ids: tuple[int, ...]
    summary: dict[str, Any]
    samples: list[dict[str, Any]]
    responses: dict[str, list[ResponseRecord]] = field(repr=False)


def _task_size(task: str, manager: Any) -> int:
    return len(manager.load([task])["tasks"][task].eval_docs)


def select_doc_ids(size: int, limit: int | None, seed: int) -> tuple[int, ...] | None:
    """A seeded random subset in dataset order, or None for every question."""
    if limit is None or limit >= size:
        return None
    return tuple(sorted(random.Random(seed).sample(range(size), limit)))


def _bootstrap(values: np.ndarray, samples: int, seed: int) -> list[float] | None:
    if samples <= 0 or len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summarize(
    samples: Sequence[Mapping[str, Any]],
    responses: Mapping[str, Sequence[ResponseRecord]],
    *,
    baseline_id: str,
    reference_ids: Sequence[str] = (),
    bootstrap_samples: int = 2000,
    seed: int = 8,
) -> dict[str, Any]:
    """Accuracy per condition (samples averaged within each question first) and paired
    differences against the baseline and any reference condition, bootstrapped over
    questions."""
    correct: dict[str, dict[int, list[float]]] = {}
    unparsed: dict[str, list[float]] = {}
    for row in samples:
        correct.setdefault(row["condition_id"], {}).setdefault(row["doc_id"], []).append(
            float(row["correct"])
        )
        unparsed.setdefault(row["condition_id"], []).append(float(row["extracted"] == UNPARSED))
    doc_ids = sorted(next(iter(correct.values())))
    per_question = {
        condition: np.array([np.mean(by_doc[doc]) for doc in doc_ids])
        for condition, by_doc in correct.items()
    }
    if any(set(by_doc) != set(doc_ids) for by_doc in correct.values()):
        raise ValueError("conditions were scored on different questions")
    conditions: dict[str, Any] = {}
    for condition, values in per_question.items():
        records = responses.get(condition, ())
        finished = [record.finish_reason for record in records if record.finish_reason]
        tokens = [record.output_tokens for record in records if record.output_tokens is not None]
        conditions[condition] = {
            "accuracy": float(values.mean()),
            "ci95": _bootstrap(values, bootstrap_samples, seed),
            "unparsed": float(np.mean(unparsed[condition])),
            "truncated": (
                float(np.mean([reason == "length" for reason in finished])) if finished else None
            ),
            "mean_output_tokens": float(np.mean(tokens)) if tokens else None,
        }
    comparisons = []
    for reference in (baseline_id, *reference_ids):
        if reference not in per_question:
            continue
        for condition, values in per_question.items():
            # Baseline vs reference would only mirror reference vs baseline.
            if condition in (reference, baseline_id):
                continue
            difference = values - per_question[reference]
            comparisons.append(
                {
                    "condition_id": condition,
                    "reference_id": reference,
                    "delta": float(difference.mean()),
                    "ci95": _bootstrap(difference, bootstrap_samples, seed),
                }
            )
    return {
        "n_questions": len(doc_ids),
        "samples_per_question": max(len(v) for by_doc in correct.values() for v in by_doc.values()),
        "conditions": conditions,
        "comparisons": comparisons,
    }


def run_benchmark(
    benchmark: str,
    conditions: Mapping[str, Generate],
    *,
    baseline_id: str = "unsteered",
    reference_ids: Sequence[str] = (),
    samples_per_prompt: int = 1,
    limit: int | None = None,
    subset_seed: int = 8,
    seed: int = 8,
    bootstrap_samples: int = 2000,
) -> BenchmarkResult:
    """Score every condition on the same questions with lm-eval's task definition."""
    from lm_eval.evaluator import simple_evaluate
    from lm_eval.tasks import TaskManager

    if benchmark not in BENCHMARK_TASKS:
        raise ValueError(f"unknown benchmark {benchmark!r}; choose from {sorted(BENCHMARK_TASKS)}")
    if baseline_id not in conditions:
        raise ValueError(f"conditions must include the baseline {baseline_id!r}")
    task = BENCHMARK_TASKS[benchmark]
    manager = TaskManager(include_path=str(TASKS_DIR), include_defaults=False)
    doc_ids = select_doc_ids(_task_size(task, manager), limit, subset_seed)
    model = WorkerLM()
    model.doc_ids = doc_ids
    rows: list[dict[str, Any]] = []
    responses: dict[str, list[ResponseRecord]] = {}
    for condition, generate in conditions.items():
        model.source = ConditionResponses(generate)
        for sample in range(samples_per_prompt):
            model.sample_id = sample
            result = simple_evaluate(
                model=model,
                tasks=[task],
                task_manager=manager,
                num_fewshot=0,
                samples={task: list(doc_ids)} if doc_ids is not None else None,
                apply_chat_template=False,
                use_cache=None,
                cache_requests=False,
                log_samples=True,
                bootstrap_iters=0,
                random_seed=seed,
                numpy_random_seed=seed,
                torch_random_seed=seed,
                fewshot_random_seed=seed,
            )
            if result is None or task not in result.get("samples", {}):
                raise RuntimeError("lm-eval returned no samples")
            for logged in result["samples"][task]:
                (extracted,) = logged["filtered_resps"]
                ((response,),) = logged["resps"]
                rows.append(
                    {
                        "condition_id": condition,
                        "sample_id": sample,
                        "doc_id": logged["doc_id"],
                        "prompt_id": f"{task}:{logged['doc_id']}",
                        "target": logged["target"],
                        "extracted": extracted,
                        "correct": float(logged[SCORE_METRIC]),
                        "response": response,
                    }
                )
        responses[condition] = list(model.source.records.values())
    summary = summarize(
        rows,
        responses,
        baseline_id=baseline_id,
        reference_ids=reference_ids,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    selected = doc_ids if doc_ids is not None else tuple(sorted({row["doc_id"] for row in rows}))
    return BenchmarkResult(benchmark, task, tuple(selected), summary, rows, responses)


__all__ = [
    "BENCHMARK_TASKS",
    "BenchmarkResult",
    "ConditionResponses",
    "WorkerLM",
    "run_benchmark",
    "select_doc_ids",
    "summarize",
]
