"""ATWU repetitiveness: weighted bigram/trigram entropy, scaled by 100.

Matches the default metric in:
https://github.com/tml-epfl/ATWU/blob/main/src/evals/metrics/paraphrase/repetitiveness.py
Higher values indicate less repetitive text; this is not a percentage.
"""

import math
from collections import Counter

from nltk import word_tokenize

from multisteer.evaluation.base import Metric, metric
from multisteer.evaluation.models import MetricScore, ResponseRecord


def _ngram_entropy(tokens: list[str], n: int) -> float:
    """Shannon entropy in bits; no available n-grams contribute zero."""
    counts = Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    total = sum(counts.values())
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def atwu_entropy(text: str) -> float:
    """Use NLTK's default word tokenization, including punctuation and case.

    Requires NLTK punkt_tab data. Empty and short responses score zero, as in ATWU.
    """
    tokens = word_tokenize(text)
    return 100 * (_ngram_entropy(tokens, 2) / 3 + 2 * _ngram_entropy(tokens, 3) / 3)


def _score(record: ResponseRecord) -> MetricScore:
    try:
        return MetricScore(value=atwu_entropy(record.response))
    except LookupError as exc:
        return MetricScore(status="error", details={"error": str(exc)})


@metric(name="repetitiveness", axes=(3,))
def repetitiveness() -> Metric:
    return Metric(_score)
