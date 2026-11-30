"""Dataset loaders with one validated dataset contract."""

import re
from pathlib import Path
from typing import Literal

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from dotenv import load_dotenv
from huggingface_hub import HfApi

from multisteer.data.datasets.models import DatasetConfigError
from multisteer.data.datasets.snapshot import DatasetProvenance, DatasetSnapshot, validate_rows
from multisteer.registry import dataset

_COMMIT = re.compile(r"[0-9a-f]{40}")


def _select(dataset: Dataset | DatasetDict, split: str | None) -> Dataset:
    if isinstance(dataset, DatasetDict):
        if split not in dataset:
            raise DatasetConfigError(
                f"select an existing split from {list(dataset)}; got {split!r}"
            )
        return dataset[split]
    if not isinstance(dataset, Dataset):
        raise DatasetConfigError("expected a Dataset or DatasetDict")
    if split is not None:
        raise DatasetConfigError("an unpartitioned dataset requires split=null")
    return dataset


def _validate_huggingface(args):
    split = args["split"]
    if not isinstance(split, str) or not split or any(c in split for c in "[]+:"):
        raise DatasetConfigError("split must name one existing physical split")


def _validate_local(args):
    if args["format"] not in ("jsonl", "parquet", "saved_dataset"):
        raise DatasetConfigError(f"unknown local dataset format: {args['format']!r}")
    if args["format"] != "saved_dataset" and args["split"] is not None:
        raise DatasetConfigError("an unpartitioned file requires split=null")


@dataset(name="huggingface", validate_args=_validate_huggingface)
def load_huggingface(
    path: str, *, split: str, revision: str = "main", name: str | None = None
) -> DatasetSnapshot:
    """Pin the revision once and validate only the requested physical split."""
    _validate_huggingface({"split": split})
    load_dotenv()
    commit = (
        revision
        if _COMMIT.fullmatch(revision)
        else HfApi().dataset_info(path, revision=revision).sha
    )
    dataset = load_dataset(path, name=name, revision=commit, split=split)
    if not isinstance(dataset, Dataset):
        raise DatasetConfigError("expected a materialized Dataset")
    return validate_rows(
        dataset,
        provenance=DatasetProvenance(
            source="huggingface", path=path, name=name, revision=commit, split=split
        ),
    )


@dataset(name="local", validate_args=_validate_local)
def load_local(
    path: str | Path,
    *,
    format: Literal["jsonl", "parquet", "saved_dataset"],
    split: str | None = None,
) -> DatasetSnapshot:
    """Read a complete local input without imposing release packaging requirements."""
    _validate_local({"format": format, "split": split})
    location = Path(path).expanduser().resolve()
    if not location.exists():
        raise DatasetConfigError(f"dataset does not exist: {location}")
    if format == "saved_dataset":
        dataset = _select(load_from_disk(str(location)), split)
    elif format in ("jsonl", "parquet"):
        if split is not None:
            raise DatasetConfigError("an unpartitioned file requires split=null")
        dataset = load_dataset(
            "json" if format == "jsonl" else "parquet", data_files=str(location), split="train"
        )
    else:
        raise DatasetConfigError(f"unknown local dataset format: {format!r}")
    return validate_rows(
        dataset,
        provenance=DatasetProvenance(
            source="local", path=str(location), split=split, format=format
        ),
    )
