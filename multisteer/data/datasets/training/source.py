"""Load configured training-dataset sources."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from datasets import DatasetDict, load_dataset
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

from multisteer.data.datasets.release import file_checksum, load_validated_release, validate_release
from multisteer.data.datasets.training.base import DatasetConfigError

_COMMIT = re.compile(r"[0-9a-f]{40}")


def load_release(
    *,
    source: Literal["local", "huggingface"],
    local_path: str | Path,
    huggingface_id: str,
    revision: str,
) -> DatasetDict:
    """Load a frozen release; AttributeDataset selects its physical split once."""
    if source == "local":
        return load_validated_release(Path(local_path).expanduser())[0]
    if source != "huggingface":
        raise DatasetConfigError(f"unknown dataset source: {source!r}")
    load_dotenv()
    # Resolve once so manifest and data cannot come from different commits. A revision that
    # already is a commit hash needs no lookup, so a cached release also loads offline.
    if _COMMIT.fullmatch(revision):
        commit = revision
    else:
        commit = HfApi().dataset_info(huggingface_id, revision=revision).sha
    path = hf_hub_download(huggingface_id, "manifest.json", repo_type="dataset", revision=commit)
    manifest = json.loads(Path(path).read_text())
    success = hf_hub_download(huggingface_id, "_SUCCESS", repo_type="dataset", revision=commit)
    if Path(success).read_text().strip() != file_checksum(Path(path)):
        raise ValueError("remote release is incomplete or its manifest changed")
    dataset = load_dataset(huggingface_id, revision=commit)
    if not isinstance(dataset, DatasetDict):
        raise DatasetConfigError("expected a release DatasetDict")
    validate_release(dataset, manifest)
    return dataset


__all__ = ["load_release"]
