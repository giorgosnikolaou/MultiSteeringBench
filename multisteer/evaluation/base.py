"""Typed response scorers and their construction context."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from inspect import signature
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from multisteer.data.datasets.training import AttributeDefinition
from multisteer.evaluation.models import Axis, MetricScore, ResponseKey, ResponseRecord
from multisteer.llm import StructuredLLMClient
from multisteer.registry import Arguments, ArgumentValidator, Definition, attach_definition

type MetricKind = Literal["response", "attribute", "pairwise"]
type ClientFactory = Callable[[Mapping[str, Any]], StructuredLLMClient]


class LanguagePredictor(Protocol):
    def predict(self, text: str) -> dict[str, float]: ...


type LanguageFactory = Callable[[Path], LanguagePredictor]


@dataclass(frozen=True)
class EvaluationContext:
    name: str
    axis: Axis
    attribute: AttributeDefinition | None
    baseline_id: str
    baselines: Mapping[ResponseKey, ResponseRecord]
    client: ClientFactory
    language_model: LanguageFactory
    # Every condition's responses, for metrics compared with a condition other than the
    # baseline (language quality against prompting).
    responses: Mapping[str, Mapping[ResponseKey, ResponseRecord]] = field(default_factory=dict)


@runtime_checkable
class ResponseMetric(Protocol):
    metadata: dict[str, Any]

    def score(self, record: ResponseRecord, /) -> MetricScore: ...


@dataclass
class Metric:
    """Adapt a response-scoring function to the metric interface."""

    score: Callable[[ResponseRecord], MetricScore]
    metadata: dict[str, Any] = field(default_factory=dict)


type PreparedMetric = ResponseMetric


@dataclass(frozen=True)
class MetricDefinition(Definition):
    kind: MetricKind = "response"
    axes: tuple[Axis, ...] = (1, 2, 3)

    def create(self, args: Arguments, **runtime: Any) -> PreparedMetric:
        injected = {key: runtime[key] for key in self.injected}
        result = super().create(args, **injected)
        if not isinstance(result, ResponseMetric):
            raise TypeError(f"{self.name}: factory must return ResponseMetric")
        return result


class _MetricDecorator(Protocol):
    def __call__[T: Callable[..., PreparedMetric]](self, factory: T) -> T: ...


def metric(
    *,
    name: str,
    kind: MetricKind = "response",
    axes: tuple[Axis, ...] | None = None,
    validate_args: ArgumentValidator | None = None,
) -> _MetricDecorator:
    """Annotate a function or class; registration remains explicit in registry.py."""
    if kind not in {"response", "attribute", "pairwise"}:
        raise ValueError(f"unknown metric kind: {kind}")

    def decorate[T: Callable[..., PreparedMetric]](factory: T) -> T:
        return attach_definition(
            factory,
            MetricDefinition(
                name=name,
                domain="metric",
                implementation=factory,
                injected=("context",) if "context" in signature(factory).parameters else (),
                validate_args=validate_args,
                kind=kind,
                axes=axes if axes is not None else ((2,) if kind == "attribute" else (1, 2, 3)),
            ),
        )

    return decorate


def binary_outcome(passed: bool, **details: Any) -> MetricScore:
    return MetricScore(value=float(passed), success=passed, details={"passed": passed, **details})
