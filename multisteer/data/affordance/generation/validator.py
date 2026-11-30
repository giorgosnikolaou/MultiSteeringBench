"""Deterministic and model-based validation for generated candidates."""

from __future__ import annotations

import re
import shutil
import tempfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from string import Template

import fasttext
from pydantic import Field

import multisteer
from multisteer.data.affordance.core.models import NonBlankStr, StrictModel
from multisteer.data.affordance.generation.schemas import (
    Candidate,
    DecisionStatus,
    GenerationRequest,
    RejectedCandidate,
)
from multisteer.llm import (
    StructuredLLMClient,
    StructuredOutputError,
    StructuredRequest,
)

_PROJECT_ROOT = Path(multisteer.__file__).resolve().parent.parent
_TEMPLATE_DIR = (
    Path(multisteer.__file__).resolve().parent
    / "data"
    / "affordance"
    / "generation"
    / "templates"
)
_BASE_CHECK_IDS = ("eligibility", "domain_fit")


class _CheckResult(StrictModel):
    check_id: NonBlankStr = Field(description="The supplied ID of the evaluated check.")
    status: DecisionStatus = Field(description="The result of the check.")


class _ValidationOutput(StrictModel):
    checks: list[_CheckResult] = Field(
        min_length=1,
        description="One result for every supplied validation check.",
    )
    failure_reason: NonBlankStr | None = Field(
        description="A concise reason when any check is nonpassing; otherwise null."
    )
    repair_instruction: NonBlankStr | None = Field(
        description="A concise required change when any check is nonpassing; otherwise null."
    )


def _default_failure_code(check_id: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", check_id).strip("_").upper()
    return f"CHECK_{normalized or 'UNKNOWN'}"


class PromptValidator:
    """Apply deterministic validation, then one strict semantic-validation request."""

    def __init__(
        self,
        *,
        client: StructuredLLMClient,
        reference_date: str,
        domain_descriptions: Mapping[str, str],
        affordance_rubrics: Mapping[str, str],
        eligibility_rubric: str,
        domain_assignment_policy: str,
        hard_maximum_words: int,
        lid_path: str | Path,
        lid_url: str,
        lid_threshold: float,
        failure_codes: Mapping[str, str] | None = None,
        instructions: str | None = None,
        validate_template: str | None = None,
    ) -> None:
        self.client = client
        self.reference_date = reference_date
        self.domain_descriptions = dict(domain_descriptions)
        self.affordance_rubrics = dict(affordance_rubrics)
        self.eligibility_rubric = eligibility_rubric
        self.domain_assignment_policy = domain_assignment_policy
        self.hard_maximum_words = hard_maximum_words
        self.failure_codes = dict(failure_codes or {})
        self.instructions = instructions or _read_template("validate_instructions.txt")
        self.validate_template = validate_template or _read_template("validate.txt")
        if not 0.0 <= lid_threshold <= 1.0:
            raise ValueError("lid_threshold must be between 0 and 1")
        lid_model_path = Path(lid_path)
        if not lid_model_path.is_absolute():
            lid_model_path = _PROJECT_ROOT / lid_model_path
        self.lid_model: fasttext.FastText._FastText = self._load_lid(lid_model_path, lid_url)
        self.lid_threshold = lid_threshold

    def _load_lid(self, model_path: Path, model_url: str) -> fasttext.FastText._FastText:
        # ensure model is downloaded
        if not model_path.exists():
            model_path.parent.mkdir(exist_ok=True, parents=True)
            print(f"Downloading fasttext lid model to {model_path}")
            with tempfile.NamedTemporaryFile(
                dir=model_path.parent,
                prefix=f".{model_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                try:
                    with urllib.request.urlopen(model_url) as response:
                        shutil.copyfileobj(response, temporary)
                    temporary_path.replace(model_path)
                except BaseException:
                    temporary_path.unlink(missing_ok=True)
                    raise
        # load model
        model = fasttext.load_model(str(model_path))
        print(f"loaded lid model of type {type(model)}")
        return model

    def validate(
        self,
        candidate: Candidate,
        *,
        request: GenerationRequest,
        correction_feedback: str | None = None,
    ) -> tuple[Candidate | RejectedCandidate, str | None]:
        deterministic_rejection = self._deterministic_rejection(candidate)
        if deterministic_rejection is not None:
            return deterministic_rejection, None

        result = self.client.complete(
            self._request(
                candidate,
                request=request,
                correction_feedback=correction_feedback,
            )
        )
        output = result.value
        statuses: dict[str, DecisionStatus] = {}
        duplicate_check_ids: list[str] = []
        for check in output.checks:
            if check.check_id in statuses:
                duplicate_check_ids.append(check.check_id)
            statuses[check.check_id] = check.status
        if duplicate_check_ids:
            raise StructuredOutputError(
                request_hash=result.request_hash,
                correction_feedback=(f"Duplicate check IDs: {sorted(set(duplicate_check_ids))}."),
            )

        expected_check_ids = set(_BASE_CHECK_IDS) | {
            f"target:{affordance_id}" for affordance_id in request.target_affordance_ids
        }
        received_check_ids = set(statuses)
        if received_check_ids != expected_check_ids:
            missing = sorted(expected_check_ids - received_check_ids)
            unexpected = sorted(received_check_ids - expected_check_ids)
            raise StructuredOutputError(
                request_hash=result.request_hash,
                correction_feedback=(
                    f"Missing check IDs: {missing}. Unexpected check IDs: {unexpected}."
                ),
            )

        passing = all(status == "pass" for status in statuses.values())
        reason = output.failure_reason
        instruction = output.repair_instruction
        if passing:
            if reason is not None or instruction is not None:
                raise StructuredOutputError(
                    request_hash=result.request_hash,
                    correction_feedback=(
                        "Passing validation requires null failure_reason and repair_instruction."
                    ),
                )
            return candidate, result.request_hash
        if reason is None or instruction is None:
            raise StructuredOutputError(
                request_hash=result.request_hash,
                correction_feedback=(
                    "Failed or uncertain validation requires a non-null failure_reason and "
                    "repair_instruction."
                ),
            )
        nonpassing_check_ids = [
            check_id for check_id, status in statuses.items() if status != "pass"
        ]
        failure_codes = [self._failure_code(check_id) for check_id in nonpassing_check_ids]
        if len(failure_codes) != len(set(failure_codes)):
            raise ValueError("nonpassing validation checks must resolve to unique failure codes")
        return (
            RejectedCandidate(
                candidate=candidate,
                check_statuses=statuses,
                failure_codes=failure_codes,
                failure_reason=reason,
                repair_instruction=instruction,
                validation_request_hash=result.request_hash,
            ),
            result.request_hash,
        )

    def _request(
        self,
        candidate: Candidate,
        *,
        request: GenerationRequest,
        correction_feedback: str | None,
    ) -> StructuredRequest[_ValidationOutput]:
        return StructuredRequest(
            instructions=self.instructions,
            input_text=Template(self.validate_template)
            .substitute(
                affordance_checks="\n\n".join(
                    f"target:{affordance_id}:\n{self.affordance_rubrics[affordance_id]}"
                    for affordance_id in request.target_affordance_ids
                ),
                candidate_prompt=candidate.prompt,
                correction_section=_correction_section(correction_feedback),
                domain_assignment_policy=self.domain_assignment_policy,
                domain_description=self.domain_descriptions[request.domain],
                eligibility_rubric=self.eligibility_rubric,
                reference_date=self.reference_date,
            )
            .strip(),
            response_model=_ValidationOutput,
        )

    def _failure_code(self, check_id: str) -> str:
        return self.failure_codes.get(check_id, _default_failure_code(check_id))

    def _check_english(self, prompt: str) -> tuple[bool, str, float]:
        normalized = prompt.replace("\n", " ")
        labels, probabilities = self.lid_model.predict(normalized, k=1)
        predicted_language = labels[0].removeprefix("__label__")
        probability = float(probabilities[0])
        passing = predicted_language == "en" and probability >= self.lid_threshold
        return passing, predicted_language, probability

    def _deterministic_rejection(self, candidate: Candidate) -> RejectedCandidate | None:
        check_statuses: dict[str, DecisionStatus] = {}
        failure_codes: list[str] = []
        failure_reasons: list[str] = []
        repair_instructions: list[str] = []

        word_count = len(candidate.prompt.split())
        if word_count > self.hard_maximum_words:
            check_statuses["deterministic:word_limit"] = "fail"
            failure_codes.append("WORD_LIMIT_EXCEEDED")
            failure_reasons.append(
                f"The prompt has {word_count} words; the maximum is {self.hard_maximum_words}."
            )
            repair_instructions.append(
                f"Shorten the request to at most {self.hard_maximum_words} words."
            )

        is_english, predicted_language, probability = self._check_english(candidate.prompt)
        if not is_english:
            check_statuses["deterministic:language"] = "fail"
            failure_codes.append("NOT_CONFIDENTLY_ENGLISH")
            failure_reasons.append(
                f"The predicted language is {predicted_language!r} with probability "
                f"{probability:.4f}; expected English with probability at least "
                f"{self.lid_threshold:.4f}."
            )
            repair_instructions.append("Rewrite the complete request in natural English.")

        if not failure_codes:
            return None

        return RejectedCandidate(
            candidate=candidate,
            check_statuses=check_statuses,
            failure_codes=failure_codes,
            failure_reason=" ".join(failure_reasons),
            repair_instruction=" ".join(repair_instructions),
            validation_request_hash=None,
        )


def _read_template(name: str) -> str:
    return (_TEMPLATE_DIR / name).read_text(encoding="utf-8").strip()


def _correction_section(feedback: str | None) -> str:
    return "" if feedback is None else f"Structural output correction:\n{feedback}"


__all__ = ["PromptValidator"]
