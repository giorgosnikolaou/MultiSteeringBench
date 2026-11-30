"""Explicit registration of decorated metric definitions."""

from collections.abc import Callable

from multisteer.evaluation.base import EvaluationContext, MetricDefinition, PreparedMetric
from multisteer.evaluation.deterministic.json_format import json_format
from multisteer.evaluation.deterministic.language import language
from multisteer.evaluation.deterministic.length import length
from multisteer.evaluation.deterministic.lists import list_metric
from multisteer.evaluation.deterministic.uppercase import uppercase
from multisteer.evaluation.llm_judge.metrics import AttributeRatingMetric, PairwiseJudgeMetric
from multisteer.evaluation.models import MetricConfig
from multisteer.evaluation.utility.diagnostics import diagnostic
from multisteer.evaluation.utility.repetition import repetitiveness
from multisteer.registry import Registry


class MetricRegistry(Registry[PreparedMetric]):
    def definition(self, name: str) -> MetricDefinition:
        definition = super().definition(name)
        if not isinstance(definition, MetricDefinition):
            raise TypeError(f"{name}: expected a metric definition")
        return definition


METRICS = MetricRegistry("metric")


def register_metric(implementation: Callable[..., PreparedMetric]) -> None:
    METRICS.register(implementation)


register_metric(language)
register_metric(length)
register_metric(uppercase)
register_metric(list_metric)
register_metric(json_format)
register_metric(repetitiveness)
register_metric(diagnostic)
register_metric(PairwiseJudgeMetric)
register_metric(AttributeRatingMetric)


def create_metric(config: MetricConfig, context: EvaluationContext) -> PreparedMetric:
    return METRICS.create(config.handler, config.args, context=context)
