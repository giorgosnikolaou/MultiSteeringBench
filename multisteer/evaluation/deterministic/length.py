"""Word counts with a configured comparison and threshold."""

import operator as comparisons
from typing import Literal
from unicodedata import normalize

from multisteer.evaluation.base import Metric, binary_outcome, metric
from multisteer.evaluation.models import MetricScore, ResponseRecord

OPERATORS = {
    "lt": comparisons.lt,
    "le": comparisons.le,
    "ge": comparisons.ge,
    "gt": comparisons.gt,
}


def word_count(text: str) -> int:
    """Count NLTK word tokens containing a Unicode letter or number.

    Normalize canonical Unicode equivalents and skip sentence segmentation, so
    no downloaded Punkt model is needed. This uses Treebank-style word rules,
    not language-specific segmentation for scripts without word separators.
    """
    from nltk import word_tokenize

    tokens = word_tokenize(normalize("NFC", text), preserve_line=True)
    return sum(any(char.isalnum() for char in token) for token in tokens)


@metric(name="word_count", kind="attribute")
def length(*, operator: Literal["lt", "le", "ge", "gt"], threshold: int) -> Metric:
    if operator not in OPERATORS or type(threshold) is not int or threshold < 0:
        raise ValueError("require operator lt/le/ge/gt and a nonnegative integer threshold")
    compare = OPERATORS[operator]

    def score(record: ResponseRecord) -> MetricScore:
        count = word_count(record.response)
        return binary_outcome(
            compare(count, threshold), word_count=count, tokenization="nltk_word_tokenize"
        )

    return Metric(score)
