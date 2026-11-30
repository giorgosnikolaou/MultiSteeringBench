"""Publish a frozen, validated release to a private Hugging Face dataset repo."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import hydra
from datasets import DatasetDict, load_dataset
from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from omegaconf import DictConfig

from multisteer.data.affordance.core.artifacts import write_json
from multisteer.data.datasets.release import (
    file_checksum,
    load_validated_release,
    validate_release,
)

LOGGER = logging.getLogger(__name__)


def _private(api: HfApi, repo_id: str) -> None:
    if not api.dataset_info(repo_id).private:
        raise ValueError(f"refusing to upload to non-private repository: {repo_id}")


def _verify_remote(
    api: HfApi,
    repo_id: str,
    commit: str,
    manifest: dict[str, Any],
    token: str | None,
) -> None:
    _private(api, repo_id)
    # A fresh local cache ensures verification reads the published Parquet files.
    with tempfile.TemporaryDirectory(prefix="multisteer-hf-verify-") as cache:
        remote = load_dataset(repo_id, revision=commit, token=token, cache_dir=cache)
        if not isinstance(remote, DatasetDict):
            raise ValueError("published dataset is not a three-split DatasetDict")
        validate_release(remote, manifest)
        for name, checksum in manifest["files"].items():
            path = hf_hub_download(
                repo_id, name, repo_type="dataset", revision=commit, token=token, cache_dir=cache
            )
            if file_checksum(Path(path)) != checksum:
                raise ValueError(f"published release metadata mismatch: {name}")
        path = hf_hub_download(
            repo_id,
            "manifest.json",
            repo_type="dataset",
            revision=commit,
            token=token,
            cache_dir=cache,
        )
        if json.loads(Path(path).read_text()) != manifest:
            raise ValueError("published manifest differs from local release")
        success = hf_hub_download(
            repo_id,
            "_SUCCESS",
            repo_type="dataset",
            revision=commit,
            token=token,
            cache_dir=cache,
        )
        if Path(success).read_text().strip() != file_checksum(Path(path)):
            raise ValueError("published release completion marker is invalid")
    _private(api, repo_id)


def publish_dataset(
    package_path: Path, repo_id: str, *, token: str | None = None
) -> dict[str, Any]:
    """Upload only release assets; version tags are immutable and retries are safe."""
    if len(repo_id.split("/")) != 2 or not all(repo_id.split("/")):
        raise ValueError("repo_id must be namespace/dataset-name")
    dataset, manifest = load_validated_release(package_path)
    version = str(manifest["dataset"]["version"])
    tag = f"v{version}"
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    _private(api, repo_id)
    existing = {
        ref.name: ref.target_commit for ref in api.list_repo_refs(repo_id, repo_type="dataset").tags
    }
    if tag in existing:
        # A retry verifies the immutable version; it never overwrites a release tag.
        commit = existing[tag]
        _verify_remote(api, repo_id, commit, manifest, token)
    else:
        _private(api, repo_id)
        dataset.push_to_hub(
            repo_id,
            private=True,
            token=token,
            commit_message=f"Upload affordance {version} split data",
        )
        _private(api, repo_id)
        files = [*manifest["files"], "manifest.json", "_SUCCESS"]
        # Protect the documentation commit against a concurrent writer.
        parent = api.dataset_info(repo_id).sha
        result = api.create_commit(
            repo_id,
            repo_type="dataset",
            parent_commit=parent,
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(package_path / name))
                for name in files
            ],
            commit_message=f"Document frozen affordance {version} release",
        )
        commit = result.oid
        _verify_remote(api, repo_id, commit, manifest, token)
        api.create_tag(repo_id, tag=tag, revision=commit, repo_type="dataset", exist_ok=False)
        if api.dataset_info(repo_id, revision=tag).sha != commit:
            raise ValueError("published release tag does not resolve to the verified commit")
    _private(api, repo_id)
    receipt = {
        "repo_id": repo_id,
        "tag": tag,
        "commit": commit,
        "private": True,
        "release_fingerprint": manifest["release_fingerprint"],
        "split_sizes": manifest["split_sizes"],
    }
    # Keep receipts outside the frozen dataset package.
    write_json(package_path.parent / "publication.json", receipt)
    LOGGER.info("Verified private release https://huggingface.co/datasets/%s/tree/%s", repo_id, tag)
    return receipt


@hydra.main(
    version_base=None,
    config_path="../../../configs",
    config_name="affordance/publish_affordance_dataset",
)
def main(cfg: DictConfig) -> None:
    load_dotenv()
    publish_dataset(Path(str(cfg.package_path)), str(cfg.repo_id))


if __name__ == "__main__":
    main()
