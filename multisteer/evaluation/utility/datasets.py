"""Dataset loaders for utility benchmark tasks that do not fit one Hugging Face config."""

from functools import cache
from typing import Any

MMLU_REDUX = "edinburgh-dawg/mmlu-redux-2.0"
# The 57 MMLU subjects, each a separate config of MMLU-Redux 2.0 (100 questions each).
MMLU_SUBJECTS = (
    "abstract_algebra", "anatomy", "astronomy", "business_ethics", "clinical_knowledge",
    "college_biology", "college_chemistry", "college_computer_science", "college_mathematics",
    "college_medicine", "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics", "formal_logic",
    "global_facts", "high_school_biology", "high_school_chemistry",
    "high_school_computer_science", "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics", "high_school_physics",
    "high_school_psychology", "high_school_statistics", "high_school_us_history",
    "high_school_world_history", "human_aging", "human_sexuality", "international_law",
    "jurisprudence", "logical_fallacies", "machine_learning", "management", "marketing",
    "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
    "philosophy", "prehistory", "professional_accounting", "professional_law",
    "professional_medicine", "professional_psychology", "public_relations",
    "security_studies", "sociology", "us_foreign_policy", "virology", "world_religions",
)  # fmt: skip


def mmlu_redux_dataset(revision: str, **_: Any) -> Any:
    """All subjects in alphabetical order, keeping only questions the annotators marked ok.

    lm-eval passes task metadata as extra keyword arguments, which are ignored. lm-eval
    rebuilds the task, and so calls this, on every scoring pass; loading the 57 subjects takes
    about 30 seconds, so the result is kept for the life of the process.
    """
    return _load_mmlu_redux(revision)


@cache
def _load_mmlu_redux(revision: str) -> Any:
    from datasets import DatasetDict, concatenate_datasets, load_dataset

    parts = []
    for subject in MMLU_SUBJECTS:
        test = load_dataset(MMLU_REDUX, subject, revision=revision, split="test")
        test = test.filter(lambda row: row["error_type"] == "ok")
        test = test.select_columns(["question", "choices", "answer"])
        parts.append(test.add_column("subject", [subject] * len(test)))
    return DatasetDict({"test": concatenate_datasets(parts)})


__all__ = ["MMLU_REDUX", "MMLU_SUBJECTS", "mmlu_redux_dataset"]
