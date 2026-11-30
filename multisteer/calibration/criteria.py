"""Pure criterion factories, including positional composition: weighted_sum(*terms)."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import Field

from multisteer.core import FrozenModel, Identifier
from multisteer.registry import Definition, Registry, attach_definition


class CriterionConfig(FrozenModel):
    handler: Identifier
    args: dict[str, Any] | tuple[Any, ...] = Field(default_factory=dict)


class CriterionResult(FrozenModel):
    value: float = Field(allow_inf_nan=False)
    details: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class Criterion:
    inputs: frozenset[str]
    score: Callable[[Mapping[str, float]], CriterionResult]

    def __call__(self, values: Mapping[str, float]) -> CriterionResult:
        return self.score(values)


CRITERIA: Registry[Criterion] = Registry("criterion")


def criterion(*, name: str):
    def decorate[T: Callable[..., Criterion]](factory: T) -> T:
        return attach_definition(factory, Definition(name, "criterion", factory))

    return decorate


def register_criterion(factory: Callable[..., Criterion]) -> None:
    CRITERIA.register(factory)


def create_criterion(config: CriterionConfig | dict[str, Any]) -> Criterion:
    config = CriterionConfig.model_validate(config)
    return CRITERIA.create(config.handler, config.args)


def _reducer(inputs: Sequence[str], name: str, reduce: Callable[[list[float]], float]) -> Criterion:
    names = tuple(inputs)

    def score(values: Mapping[str, float]) -> CriterionResult:
        selected = {key: values[key] for key in names}
        return CriterionResult(
            value=reduce(list(selected.values())),
            details={
                "handler": name,
                "inputs": selected,
            },
        )

    return Criterion(frozenset(names), score)


@criterion(name="mean")
def mean(*, inputs: Sequence[str]) -> Criterion:
    return _reducer(inputs, "mean", lambda x: math.fsum(x) / len(x))


@criterion(name="minimum")
def minimum(*, inputs: Sequence[str]) -> Criterion:
    return _reducer(inputs, "minimum", min)


@criterion(name="mean_lower_tail")
def mean_lower_tail(
    *, inputs: Sequence[str], tail_fraction: float = 0.25, tail_weight: float = 0.25
) -> Criterion:
    names = tuple(inputs)
    k = max(1, math.ceil(tail_fraction * len(names)))

    def score(values: Mapping[str, float]) -> CriterionResult:
        weakest = sorted(names, key=lambda key: (values[key], key))[:k]
        average = math.fsum(values[key] for key in names) / len(names)
        tail = math.fsum(values[key] for key in weakest) / k
        return CriterionResult(
            value=(1 - tail_weight) * average + tail_weight * tail,
            details={
                "handler": "mean_lower_tail",
                "mean": average,
                "tail_mean": tail,
                "weakest_inputs": weakest,
                "tail_weight": tail_weight,
            },
        )

    return Criterion(frozenset(names), score)


@criterion(name="geometric_mean")
def geometric_mean(*, inputs: Sequence[str], epsilon: float = 1e-6) -> Criterion:
    def reduce(values: list[float]) -> float:
        return math.exp(math.fsum(math.log(max(x, epsilon)) for x in values) / len(values))

    return _reducer(inputs, "geometric_mean", reduce)


@criterion(name="shortfall")
def shortfall(*, input: str, target: float = 0.0) -> Criterion:
    def score(values: Mapping[str, float]) -> CriterionResult:
        value = values[input]
        return CriterionResult(
            value=max(target - value, 0.0),
            details={"handler": "shortfall", "inputs": {input: value}, "target": target},
        )

    return Criterion(frozenset((input,)), score)


class WeightedTerm(FrozenModel):
    weight: float = Field(allow_inf_nan=False)
    criterion: CriterionConfig


@criterion(name="weighted_sum")
def weighted_sum(*terms: WeightedTerm | dict[str, Any]) -> Criterion:
    parsed = tuple(WeightedTerm.model_validate(term) for term in terms)
    children = tuple(create_criterion(term.criterion) for term in parsed)

    def score(values: Mapping[str, float]) -> CriterionResult:
        results = [child(values) for child in children]
        contributions = [
            term.weight * result.value for term, result in zip(parsed, results, strict=True)
        ]
        return CriterionResult(
            value=math.fsum(contributions),
            details={
                "handler": "weighted_sum",
                "terms": [
                    {
                        "index": i,
                        "weight": term.weight,
                        "contribution": contribution,
                        "result": result.model_dump(mode="json"),
                    }
                    for i, (term, result, contribution) in enumerate(
                        zip(parsed, results, contributions, strict=True)
                    )
                ],
            },
        )

    return Criterion(frozenset().union(*(child.inputs for child in children)), score)


for _factory in (mean, minimum, mean_lower_tail, geometric_mean, shortfall, weighted_sum):
    register_criterion(_factory)
