"""Generate, validate, repair, persist, and reproducibly replay prompt candidates."""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from multisteer.data.affordance.annotation.pipeline import AnnotationPipeline
from multisteer.data.affordance.annotation.schemas import AnnotatedCandidate, RejectedAnnotation
from multisteer.data.affordance.core.artifacts import write_json, write_jsonl
from multisteer.data.affordance.generation.generator import PromptGenerator
from multisteer.data.affordance.generation.schemas import (
    Candidate,
    GenerationRequest,
    RejectedCandidate,
)
from multisteer.data.affordance.generation.validator import PromptValidator
from multisteer.llm import StructuredOutputError

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _RequestRun:
    validator_accepted: Candidate | None
    annotated: AnnotatedCandidate | None
    annotation_rejected: RejectedAnnotation | None
    generation_rejected: list[RejectedCandidate]
    exhausted_reason: str | None
    last_candidate: Candidate | None
    validation_ref: tuple[str, str] | None
    generated_candidates: int
    repairs: int
    structural_errors: int
    elapsed_seconds: float


@dataclass(frozen=True)
class GenerationRunResult:
    """Complete fixed-prefix generation, validation, and annotation outcome."""

    validator_accepted: tuple[Candidate, ...]
    annotated: tuple[AnnotatedCandidate, ...]
    generation_rejected: tuple[RejectedCandidate, ...]
    annotation_rejected: tuple[RejectedAnnotation, ...]
    exhausted_requests: tuple[GenerationRequest, ...]


class GenerationPipeline:
    """Own bounded generation, validation, repair, ordering, and materialization."""

    def __init__(
        self,
        *,
        generator: PromptGenerator,
        validator: PromptValidator,
        annotation_pipeline: AnnotationPipeline,
        output_dir: Path,
        annotation_output_dir: Path,
        max_attempts_per_request: int = 3,
        max_structural_retries: int = 1,
        fresh_topic_attempt: int = 2,
        concurrency: int = 1,
    ) -> None:
        self.generator = generator
        self.validator = validator
        self.annotation_pipeline = annotation_pipeline
        self.output_dir = Path(output_dir)
        self.annotation_output_dir = Path(annotation_output_dir)
        self.max_attempts_per_request = max_attempts_per_request
        self.max_structural_retries = max_structural_retries
        self.fresh_topic_attempt = fresh_topic_attempt
        self.concurrency = concurrency

    def run(
        self,
        requests: Sequence[GenerationRequest],
    ) -> GenerationRunResult:
        ordered_requests = list(requests)
        self._preflight(ordered_requests)
        started_at = time.monotonic()
        LOGGER.info(
            "Pipeline started requests=%d concurrency=%d max_attempts=%d "
            "structural_retries=%d fresh_topic_attempt=%d",
            len(ordered_requests),
            self.concurrency,
            self.max_attempts_per_request,
            self.max_structural_retries,
            self.fresh_topic_attempt,
        )
        request_runs = self._run_requests(ordered_requests, started_at=started_at)

        validator_accepted = [
            candidate for run in request_runs if (candidate := run.validator_accepted) is not None
        ]
        annotated = [candidate for run in request_runs if (candidate := run.annotated) is not None]
        annotation_rejected = [
            rejection for run in request_runs if (rejection := run.annotation_rejected) is not None
        ]
        rejected = [rejection for run in request_runs for rejection in run.generation_rejected]
        exhausted = [
            request
            for request, run in zip(ordered_requests, request_runs, strict=True)
            if run.exhausted_reason is not None
        ]
        exhausted_details = {
            request.request_id: {
                "reason": run.exhausted_reason,
                "last_attempt": (
                    None if run.last_candidate is None else run.last_candidate.attempt
                ),
                "last_candidate_id": (
                    None if run.last_candidate is None else run.last_candidate.candidate_id
                ),
            }
            for request, run in zip(ordered_requests, request_runs, strict=True)
            if run.exhausted_reason is not None
        }
        accepted_validation_refs = dict(
            validation_ref
            for run in request_runs
            if (validation_ref := run.validation_ref) is not None
        )
        requests_by_id = {request.request_id: request for request in ordered_requests}
        report = {
            "planned_requests": len(ordered_requests),
            "validator_accepted_candidates": len(validator_accepted),
            "annotation_accepted_candidates": len(annotated),
            "annotation_rejected_candidates": len(annotation_rejected),
            "rejected_candidates": len(rejected),
            "exhausted_requests": len(exhausted),
            "generated_candidates": sum(run.generated_candidates for run in request_runs),
            "repairs": sum(run.repairs for run in request_runs),
            "structural_errors": sum(run.structural_errors for run in request_runs),
            "elapsed_seconds": round(time.monotonic() - started_at, 3),
            "accepted_by_domain": dict(
                sorted(
                    Counter(
                        requests_by_id[candidate.request_id].domain
                        for candidate in validator_accepted
                    ).items()
                )
            ),
            "accepted_by_target_tuple": dict(
                sorted(
                    Counter(
                        " + ".join(requests_by_id[candidate.request_id].target_affordance_ids)
                        for candidate in validator_accepted
                    ).items()
                )
            ),
            "annotated_by_domain": dict(
                sorted(Counter(candidate.domain for candidate in annotated).items())
            ),
            "annotation_rejection_reasons": dict(
                sorted(
                    Counter(
                        reason
                        for rejection in annotation_rejected
                        for reason in rejection.failure_codes
                    ).items()
                )
            ),
            "exhaustion": exhausted_details,
        }
        self._write_artifacts(
            requests=ordered_requests,
            accepted=validator_accepted,
            rejected=rejected,
            exhausted=exhausted,
            exhausted_details=exhausted_details,
            accepted_validation_refs=accepted_validation_refs,
            annotated=annotated,
            annotation_rejected=annotation_rejected,
            report=report,
        )
        LOGGER.info(
            "Pipeline complete requests=%d validator_accepted=%d annotated=%d "
            "annotation_rejected=%d rejected_attempts=%d exhausted=%d "
            "structural_errors=%d elapsed=%.1fs",
            len(ordered_requests),
            len(validator_accepted),
            len(annotated),
            len(annotation_rejected),
            len(rejected),
            len(exhausted),
            report["structural_errors"],
            time.monotonic() - started_at,
        )
        return GenerationRunResult(
            validator_accepted=tuple(validator_accepted),
            annotated=tuple(annotated),
            generation_rejected=tuple(rejected),
            annotation_rejected=tuple(annotation_rejected),
            exhausted_requests=tuple(exhausted),
        )

    def _run_request(self, request: GenerationRequest) -> _RequestRun:
        started_at = time.monotonic()
        validator_accepted: Candidate | None = None
        annotated: AnnotatedCandidate | None = None
        annotation_rejected: RejectedAnnotation | None = None
        generation_rejected: list[RejectedCandidate] = []
        exhausted_reason: str | None = None
        last_candidate: Candidate | None = None
        validation_ref: tuple[str, str] | None = None
        generated_candidates = 0
        repairs = 0
        structural_errors = 0

        candidate, errors = self._retry_structural(
            lambda feedback: self.generator.generate(
                request,
                correction_feedback=feedback,
            ),
            operation_name="generation",
            request_id=request.request_id,
        )
        structural_errors += errors
        if candidate is None:
            exhausted_reason = "generator_structural_failure"
        else:
            generated_candidates += 1
            current_candidate = candidate

            while True:
                last_candidate = current_candidate
                validation, errors = self._retry_structural(
                    lambda feedback, candidate=current_candidate: self.validator.validate(
                        candidate,
                        request=request,
                        correction_feedback=feedback,
                    ),
                    operation_name="validation",
                    request_id=request.request_id,
                )
                structural_errors += errors
                if validation is None:
                    exhausted_reason = "validator_structural_failure"
                    break

                decision, validation_request_hash = validation
                if isinstance(decision, Candidate):
                    if validation_request_hash is None:
                        raise RuntimeError("accepted model validation has no request hash")
                    validator_accepted = decision
                    validation_ref = (decision.candidate_id, validation_request_hash)
                    annotation_decision = self.annotation_pipeline.annotate(
                        decision, domain=request.domain
                    )
                    if isinstance(annotation_decision, AnnotatedCandidate):
                        annotated = annotation_decision
                    else:
                        annotation_rejected = annotation_decision
                    break

                generation_rejected.append(decision)
                if current_candidate.attempt + 1 >= self.max_attempts_per_request:
                    exhausted_reason = "semantic_attempt_limit"
                    break

                repairs += 1
                fresh_topic = decision.candidate.attempt + 1 >= self.fresh_topic_attempt
                nonpassing_checks = sorted(
                    check_id
                    for check_id, status in decision.check_statuses.items()
                    if status != "pass"
                )
                LOGGER.info(
                    "Repairing request_id=%s next_attempt=%d fresh_topic=%s nonpassing_checks=%s",
                    request.request_id,
                    decision.candidate.attempt + 1,
                    fresh_topic,
                    nonpassing_checks,
                )
                repaired_candidate, errors = self._retry_structural(
                    lambda feedback, rejected_candidate=decision, use_fresh_topic=fresh_topic: (
                        self.generator.repair(
                            request,
                            rejected_candidate,
                            fresh_topic=use_fresh_topic,
                            correction_feedback=feedback,
                        )
                    ),
                    operation_name="repair",
                    request_id=request.request_id,
                )
                structural_errors += errors
                if repaired_candidate is None:
                    exhausted_reason = "generator_structural_failure"
                    break

                current_candidate = repaired_candidate
                generated_candidates += 1

        return _RequestRun(
            validator_accepted=validator_accepted,
            annotated=annotated,
            annotation_rejected=annotation_rejected,
            generation_rejected=generation_rejected,
            exhausted_reason=exhausted_reason,
            last_candidate=last_candidate,
            validation_ref=validation_ref,
            generated_candidates=generated_candidates,
            repairs=repairs,
            structural_errors=structural_errors,
            elapsed_seconds=time.monotonic() - started_at,
        )

    def _retry_structural[T](
        self,
        operation: Callable[[str | None], T],
        *,
        operation_name: str,
        request_id: str,
    ) -> tuple[T | None, int]:
        correction_feedback: str | None = None
        error_count = 0
        for retry_index in range(self.max_structural_retries + 1):
            try:
                return operation(correction_feedback), error_count
            except StructuredOutputError as error:
                error_count += 1
                if retry_index == self.max_structural_retries:
                    LOGGER.warning(
                        "Structural retries exhausted request_id=%s operation=%s errors=%d",
                        request_id,
                        operation_name,
                        error_count,
                    )
                    return None, error_count
                LOGGER.warning(
                    "Structural retry request_id=%s operation=%s retry=%d/%d",
                    request_id,
                    operation_name,
                    retry_index + 1,
                    self.max_structural_retries,
                )
                correction_feedback = (
                    f"Correction attempt {retry_index + 1}: {error.correction_feedback}"
                )
        raise RuntimeError("unreachable structural retry state")

    def _run_requests(
        self,
        requests: Sequence[GenerationRequest],
        *,
        started_at: float,
    ) -> list[_RequestRun]:
        runs_by_index: dict[int, _RequestRun] = {}
        progress_interval = max(1, len(requests) // 20)

        def record(index: int, run: _RequestRun) -> None:
            runs_by_index[index] = run
            request = requests[index]
            if run.exhausted_reason is not None:
                LOGGER.warning(
                    "Request exhausted request_id=%s reason=%s last_attempt=%s elapsed=%.1fs",
                    request.request_id,
                    run.exhausted_reason,
                    None if run.last_candidate is None else run.last_candidate.attempt,
                    run.elapsed_seconds,
                )

            completed = len(runs_by_index)
            if completed % progress_interval != 0 and completed != len(requests):
                return
            completed_runs = runs_by_index.values()
            LOGGER.info(
                "Pipeline progress completed=%d/%d accepted=%d exhausted=%d "
                "rejected_attempts=%d structural_errors=%d elapsed=%.1fs",
                completed,
                len(requests),
                sum(run.annotated is not None for run in completed_runs),
                sum(run.exhausted_reason is not None for run in completed_runs),
                sum(len(run.generation_rejected) for run in completed_runs),
                sum(run.structural_errors for run in completed_runs),
                time.monotonic() - started_at,
            )

        if self.concurrency == 1 or len(requests) < 2:
            for index, request in enumerate(requests):
                record(index, self._run_request(request))
        else:
            with ThreadPoolExecutor(max_workers=min(self.concurrency, len(requests))) as executor:
                futures: dict[Future[_RequestRun], int] = {
                    executor.submit(self._run_request, request): index
                    for index, request in enumerate(requests)
                }
                for future in as_completed(futures):
                    record(futures[future], future.result())
        return [runs_by_index[index] for index in range(len(requests))]

    def _preflight(self, requests: Sequence[GenerationRequest]) -> None:
        request_ids = [request.request_id for request in requests]
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("generation request IDs must be unique")

        for request in requests:
            if request.domain not in self.generator.domain_descriptions:
                raise ValueError(f"unknown generation domain: {request.domain}")
            if request.domain not in self.validator.domain_descriptions:
                raise ValueError(f"unknown validation domain: {request.domain}")
            if len(request.target_affordance_ids) != len(set(request.target_affordance_ids)):
                raise ValueError("generation targets must be unique")
            for affordance_id in request.target_affordance_ids:
                if affordance_id not in self.generator.affordance_targets:
                    raise ValueError(f"unknown generation affordance: {affordance_id}")
                if affordance_id not in self.validator.affordance_rubrics:
                    raise ValueError(f"unknown validation affordance: {affordance_id}")

    def _write_artifacts(
        self,
        *,
        requests: Sequence[GenerationRequest],
        accepted: Sequence[Candidate],
        rejected: Sequence[RejectedCandidate],
        exhausted: Sequence[GenerationRequest],
        exhausted_details: dict[str, dict[str, Any]],
        accepted_validation_refs: dict[str, str],
        annotated: Sequence[AnnotatedCandidate],
        annotation_rejected: Sequence[RejectedAnnotation],
        report: dict[str, Any],
    ) -> None:
        write_jsonl(self.output_dir / "requests.jsonl", requests)
        write_jsonl(self.output_dir / "candidates.jsonl", accepted)
        write_jsonl(self.output_dir / "rejected-candidates.jsonl", rejected)
        write_jsonl(
            self.output_dir / "exhausted-requests.jsonl",
            [
                {
                    "request": request.model_dump(mode="json"),
                    **exhausted_details[request.request_id],
                }
                for request in exhausted
            ],
        )
        write_json(
            self.output_dir / "accepted-validation-refs.json",
            accepted_validation_refs,
        )
        write_json(self.output_dir / "report.json", report)
        write_jsonl(self.annotation_output_dir / "annotated-candidates.jsonl", annotated)
        write_jsonl(
            self.annotation_output_dir / "rejected-candidates.jsonl",
            annotation_rejected,
        )


__all__ = ["GenerationPipeline", "GenerationRunResult"]
