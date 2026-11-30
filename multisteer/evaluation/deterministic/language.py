"""Language identification using a shared local fastText model."""

from functools import cache
from pathlib import Path

from multisteer.evaluation.base import EvaluationContext, Metric, metric
from multisteer.evaluation.models import MetricScore, ResponseRecord


class LanguageIdentifier:
    def __init__(self, path: str | Path) -> None:
        import fasttext

        self.model = fasttext.load_model(str(path))
        self.predict = cache(self._predict)

    def _predict(self, text: str) -> dict[str, float]:
        labels, probabilities = self.model.predict(" ".join(text.split()), k=-1)
        return {
            label.removeprefix("__label__"): float(probability)
            for label, probability in zip(labels, probabilities, strict=True)
        }


@metric(name="language", kind="attribute")
def language(
    context: EvaluationContext,
    *,
    target_language: str,
    model_path: str | Path = Path("models/fasttext/lid.176.bin"),
    minimum_characters: int = 40,
    minimum_confidence: float = 0.5,
    short_text_is_failure: bool = False,
) -> Metric:
    if not target_language.strip() or minimum_characters < 1 or not 0 <= minimum_confidence <= 1:
        raise ValueError(
            "require a language code, positive minimum length, and confidence in [0, 1]"
        )
    identifier = context.language_model(Path(model_path).expanduser().resolve())

    def score(record: ResponseRecord) -> MetricScore:
        if len(record.response.strip()) < minimum_characters:
            if short_text_is_failure:
                return MetricScore(
                    value=0.0,
                    success=False,
                    details={"reason": "short text", "minimum_characters": minimum_characters},
                )
            return MetricScore(status="insufficient", details={"reason": "short text"})
        probabilities = identifier.predict(record.response)
        predicted = max(probabilities, key=probabilities.__getitem__)
        confidence = probabilities.get(target_language, 0.0)
        passed = predicted == target_language and confidence >= minimum_confidence
        return MetricScore(
            value=float(passed),
            success=passed,
            details={"predicted_language": predicted, "target_confidence": confidence},
        )

    return Metric(score)
