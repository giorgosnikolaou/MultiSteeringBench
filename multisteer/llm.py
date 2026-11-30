"""Cached structured-output boundary for OpenAI Responses API calls."""

from __future__ import annotations

import json
import logging
import shelve
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from fcntl import LOCK_EX, LOCK_UN, flock
from pathlib import Path
from threading import Lock
from typing import Any, Protocol, Self

from openai import OpenAI
from pydantic import BaseModel, ValidationError, model_validator

from multisteer.core import FrozenModel
from multisteer.hashing import canonical_json, sha256_text

LOGGER = logging.getLogger(__name__)


class _OpenAIClient(Protocol):
    @property
    def responses(self) -> Any: ...


class StructuredOutputError(RuntimeError):
    """A completed request whose output did not satisfy its response model."""

    def __init__(
        self,
        *,
        request_hash: str,
        correction_feedback: str,
    ) -> None:
        super().__init__(correction_feedback)
        self.request_hash = request_hash
        self.correction_feedback = correction_feedback


@dataclass(frozen=True)
class StructuredRequest[T: BaseModel]:
    instructions: str
    input_text: str
    response_model: type[T]


@dataclass(frozen=True)
class StructuredResult[T: BaseModel]:
    request_hash: str
    value: T


class CachedCompletion(FrozenModel):
    response: dict[str, Any] | None = None
    error: str | None = None

    @model_validator(mode="after")
    def has_exactly_one_outcome(self) -> Self:
        if (self.response is None) == (self.error is None):
            raise ValueError("exactly one of response or error must be set")
        return self


class ResponseCache:
    """A process-safe persistent dictionary keyed by the full canonical request."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._database_lock_path = self.path.parent / f".{self.path.name}.lock"
        self._request_lock_directory = self.path.parent / f".{self.path.name}.requests"
        self._request_lock_directory.mkdir(parents=True, exist_ok=True)
        self._database_lock = Lock()
        self._request_lock_stripes = tuple(Lock() for _ in range(256))
        self._closed = False

        # Preserve the old fail-fast behavior for invalid or inaccessible cache paths.
        with self._open_database():
            pass

    def get(self, key: str) -> CachedCompletion | None:
        with self._open_database() as database:
            value = database.get(key)
        return None if value is None else CachedCompletion.model_validate(value)

    def put(self, key: str, completion: CachedCompletion) -> None:
        with self._open_database() as database:
            database[key] = completion.model_dump(mode="json")
            database.sync()

    @contextmanager
    def request_lock(self, key: str) -> Iterator[None]:
        """Serialize identical cache misses across threads and processes."""

        digest = sha256_text(key)
        local_lock = self._request_lock_stripes[int(digest[:2], 16)]
        lock_path = self._request_lock_directory / f"{digest}.lock"
        with local_lock, self._file_lock(lock_path):
            yield

    def close(self) -> None:
        with self._database_lock:
            self._closed = True

    @contextmanager
    def _open_database(self) -> Iterator[shelve.Shelf[Any]]:
        # A shelf must be opened and closed while holding the process-wide lock. Keeping a
        # dbm handle open can otherwise let one process overwrite another process's index.
        with self._database_lock:
            if self._closed:
                raise RuntimeError("response cache is closed")
            with self._file_lock(self._database_lock_path):
                with shelve.open(str(self.path)) as database:
                    yield database

    @staticmethod
    @contextmanager
    def _file_lock(path: Path) -> Iterator[None]:
        with path.open("a+b") as lock_file:
            flock(lock_file.fileno(), LOCK_EX)
            try:
                yield
            finally:
                flock(lock_file.fileno(), LOCK_UN)


class Recorder(Protocol):
    """Receives one `record(**fields)` per completed request, cache hits included."""

    def record(self, **fields: Any) -> None: ...


class InteractionLog:
    """JSONL debug record of every structured request and its outcome for one run.

    The file is truncated when opened, so it always describes the latest run. One line is
    written per completed request, including cache hits, with the full instructions, input
    text, and parsed response or error. Records carry a monotonic ``sequence`` number
    assigned in completion order, so the file reads as the exact sequence of interactions
    even when requests run concurrently.
    """

    def __init__(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("w", encoding="utf-8")
        self._lock = Lock()
        self._sequence = 0

    def record(self, **fields: Any) -> None:
        with self._lock:
            self._sequence += 1
            entry = {
                "sequence": self._sequence,
                "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
                **fields,
            }
            self._file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            self._file.close()


_RULE_WIDTH = 100


def render_interaction_log(source: Path, destination: Path) -> int:
    """Render a JSONL interaction log as a human-readable text transcript.

    Each call becomes one block showing only the role, model, instructions, input text,
    and parsed response (or error). Returns the number of rendered calls.
    """

    source = Path(source)
    destination = Path(destination)
    blocks: list[str] = []
    # Split on newlines only: entries are written with ensure_ascii=False, so a response may
    # contain other characters splitlines() treats as line breaks (e.g. U+2028).
    for line in source.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            blocks.append(_render_interaction(json.loads(line)))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return len(blocks)


def _render_interaction(entry: dict[str, Any]) -> str:
    sequence = entry.get("sequence")
    role = entry.get("role") or "unknown role"
    model = entry.get("model") or "unknown model"
    heavy_rule = "=" * _RULE_WIDTH
    title = f"CALL {sequence}  |  {role}  |  {model}"
    sections = [
        ("INSTRUCTIONS", str(entry.get("instructions") or "").rstrip()),
        ("INPUT", str(entry.get("input_text") or "").rstrip()),
    ]
    if entry.get("error") is not None:
        sections.append(("ERROR", str(entry["error"]).rstrip()))
    else:
        response = entry.get("response")
        sections.append(("RESPONSE", json.dumps(response, ensure_ascii=False, indent=2)))
    parts = [heavy_rule, title, heavy_rule]
    for heading, body in sections:
        parts.append("")
        parts.append(f"--- {heading} {'-' * max(0, _RULE_WIDTH - len(heading) - 5)}")
        parts.append(body)
    return "\n".join(parts)


class StructuredLLMClient:
    """Call one OpenAI model and cache its parsed structured response."""

    def __init__(
        self,
        *,
        openai_client: _OpenAIClient,
        cache: ResponseCache,
        api_model: str,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        interaction_log: Recorder | None = None,
        role: str | None = None,
    ) -> None:
        self.openai_client = openai_client
        self.cache = cache
        self.api_model = api_model
        self.interaction_log = interaction_log
        self.role = role
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self._statistics_lock = Lock()
        self._cache_hits = 0
        self._new_api_requests = 0
        self._failed_api_requests = 0
        self._input_tokens = 0
        self._cached_input_tokens = 0
        self._output_tokens = 0
        self._api_options: dict[str, Any] = {"store": False}
        if reasoning_effort is not None:
            self._api_options["reasoning"] = {"effort": reasoning_effort}
        if temperature is not None:
            self._api_options["temperature"] = temperature
        if max_output_tokens is not None:
            self._api_options["max_output_tokens"] = max_output_tokens
        if timeout_seconds is not None:
            self._api_options["timeout"] = timeout_seconds

    def effective_request(self, request: StructuredRequest[Any]) -> str:
        identity = {
            "api_model": self.api_model,
            "input_text": request.input_text,
            "instructions": request.instructions,
            "max_output_tokens": self.max_output_tokens,
            "reasoning_effort": self.reasoning_effort,
            "response_schema": request.response_model.model_json_schema(by_alias=True),
            "temperature": self.temperature,
        }
        return canonical_json(identity)

    def request_hash(self, request: StructuredRequest[Any]) -> str:
        return sha256_text(self.effective_request(request))

    @property
    def statistics(self) -> dict[str, int]:
        """Return a consistent snapshot of this client's runtime counters."""

        with self._statistics_lock:
            return {
                "cache_hits": self._cache_hits,
                "new_api_requests": self._new_api_requests,
                "failed_api_requests": self._failed_api_requests,
                "input_tokens": self._input_tokens,
                "cached_input_tokens": self._cached_input_tokens,
                "output_tokens": self._output_tokens,
            }

    def complete[T: BaseModel](self, request: StructuredRequest[T]) -> StructuredResult[T]:
        effective_request = self.effective_request(request)
        request_hash = sha256_text(effective_request)
        with self.cache.request_lock(effective_request):
            return self._complete_once(
                request,
                effective_request=effective_request,
                request_hash=request_hash,
            )

    def _complete_once[T: BaseModel](
        self,
        request: StructuredRequest[T],
        *,
        effective_request: str,
        request_hash: str,
    ) -> StructuredResult[T]:
        cached = self.cache.get(effective_request)
        if cached is not None:
            with self._statistics_lock:
                self._cache_hits += 1
            if cached.error is not None:
                self._log_interaction(
                    request, request_hash=request_hash, source="cache", error=cached.error
                )
                raise StructuredOutputError(
                    request_hash=request_hash,
                    correction_feedback=cached.error,
                )
            try:
                value = request.response_model.model_validate(cached.response)
            except ValidationError as error:
                raise RuntimeError(
                    "cached response no longer satisfies its response model"
                ) from error
            self._log_interaction(
                request, request_hash=request_hash, source="cache", response=cached.response
            )
            return StructuredResult(request_hash=request_hash, value=value)

        started_at = time.monotonic()
        with self._statistics_lock:
            self._new_api_requests += 1
        try:
            api_response = self.openai_client.responses.parse(
                model=self.api_model,
                instructions=request.instructions,
                input=request.input_text,
                text_format=request.response_model,
                **self._api_options,
            )
        except ValidationError as error:
            self._record_api_failure()
            message = (
                "Return output that satisfies the response model: "
                f"{canonical_json(error.errors(include_input=False, include_url=False))}"
            )
            self.cache.put(effective_request, CachedCompletion(error=message))
            LOGGER.warning(
                "API returned invalid structured output model=%s request_hash=%s elapsed=%.1fs",
                self.api_model,
                request_hash[:12],
                time.monotonic() - started_at,
            )
            self._log_interaction(
                request,
                request_hash=request_hash,
                source="api",
                started_at=started_at,
                error=message,
            )
            raise StructuredOutputError(
                request_hash=request_hash,
                correction_feedback=message,
            ) from error
        except Exception as error:
            self._record_api_failure()
            LOGGER.error(
                "API request failed model=%s request_hash=%s error_type=%s elapsed=%.1fs",
                self.api_model,
                request_hash[:12],
                type(error).__name__,
                time.monotonic() - started_at,
            )
            self._log_interaction(
                request,
                request_hash=request_hash,
                source="api",
                started_at=started_at,
                error=f"{type(error).__name__}: {error}",
            )
            raise

        input_tokens, cached_input_tokens, output_tokens = self._record_usage(api_response)
        value = api_response.output_parsed
        if value is None:
            self._record_api_failure()
            message = f"Response produced no parsed output (status: {api_response.status})."
            self.cache.put(effective_request, CachedCompletion(error=message))
            LOGGER.warning(
                "API produced no parsed output model=%s request_hash=%s status=%s elapsed=%.1fs",
                self.api_model,
                request_hash[:12],
                api_response.status,
                time.monotonic() - started_at,
            )
            self._log_interaction(
                request,
                request_hash=request_hash,
                source="api",
                started_at=started_at,
                error=message,
                usage=(input_tokens, cached_input_tokens, output_tokens),
            )
            raise StructuredOutputError(
                request_hash=request_hash,
                correction_feedback=message,
            )

        response_payload = value.model_dump(mode="json", by_alias=True)
        self.cache.put(effective_request, CachedCompletion(response=response_payload))
        self._log_interaction(
            request,
            request_hash=request_hash,
            source="api",
            started_at=started_at,
            response=response_payload,
            usage=(input_tokens, cached_input_tokens, output_tokens),
        )
        LOGGER.info(
            "API completed model=%s request_hash=%s elapsed=%.1fs input_tokens=%d "
            "cached_input_tokens=%d output_tokens=%d",
            self.api_model,
            request_hash[:12],
            time.monotonic() - started_at,
            input_tokens,
            cached_input_tokens,
            output_tokens,
        )
        return StructuredResult(request_hash=request_hash, value=value)

    def _log_interaction(
        self,
        request: StructuredRequest[Any],
        *,
        request_hash: str,
        source: str,
        started_at: float | None = None,
        response: dict[str, Any] | None = None,
        error: str | None = None,
        usage: tuple[int, int, int] | None = None,
    ) -> None:
        if self.interaction_log is None:
            return
        self.interaction_log.record(
            role=self.role,
            model=self.api_model,
            request_hash=request_hash,
            source=source,
            elapsed_seconds=(
                None if started_at is None else round(time.monotonic() - started_at, 3)
            ),
            api_options=dict(self._api_options),
            response_model=request.response_model.__name__,
            instructions=request.instructions,
            input_text=request.input_text,
            response=response,
            error=error,
            usage=(
                None
                if usage is None
                else {
                    "input_tokens": usage[0],
                    "cached_input_tokens": usage[1],
                    "output_tokens": usage[2],
                }
            ),
        )

    def _record_api_failure(self) -> None:
        with self._statistics_lock:
            self._failed_api_requests += 1

    def _record_usage(self, response: Any) -> tuple[int, int, int]:
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        input_details = getattr(usage, "input_tokens_details", None)
        cached_input_tokens = int(getattr(input_details, "cached_tokens", 0) or 0)
        with self._statistics_lock:
            self._input_tokens += input_tokens
            self._cached_input_tokens += cached_input_tokens
            self._output_tokens += output_tokens
        return input_tokens, cached_input_tokens, output_tokens


def structured_client(
    profile: Mapping[str, Any],
    cache: ResponseCache,
    *,
    interaction_log: Recorder | None = None,
    role: str | None = None,
) -> StructuredLLMClient:
    """Build a client from a `configs/llm_api/` profile (model, base_url, request options)."""

    request = profile["request"]
    timeout_seconds = request.get("timeout_seconds")
    openai_client = OpenAI(
        base_url=profile["base_url"],
        max_retries=request.get("max_retries", 2),
        timeout=timeout_seconds,
    )
    return StructuredLLMClient(
        openai_client=openai_client,
        cache=cache,
        api_model=profile["model"],
        reasoning_effort=request.get("reasoning_effort"),
        temperature=request.get("temperature"),
        max_output_tokens=request.get("max_output_tokens"),
        timeout_seconds=timeout_seconds,
        interaction_log=interaction_log,
        role=role,
    )


__all__ = [
    "CachedCompletion",
    "InteractionLog",
    "Recorder",
    "ResponseCache",
    "StructuredLLMClient",
    "StructuredOutputError",
    "StructuredRequest",
    "StructuredResult",
    "render_interaction_log",
    "structured_client",
]
