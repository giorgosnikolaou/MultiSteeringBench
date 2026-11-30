"""Canonical content fingerprints and validation for frozen dataset releases."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import DatasetDict, load_from_disk

from multisteer.data.datasets.stratification import SPLIT_NAMES, balance_report
from multisteer.hashing import canonical_json, compute_content_hash, sha256_text


def canonical_rows(dataset: DatasetDict) -> dict[str, list[dict[str, Any]]]:
    """Reconstruct internal IDs for validation without adding them to exported rows."""
    if set(dataset) != set(SPLIT_NAMES):
        raise ValueError(f"release must contain exactly {SPLIT_NAMES}")
    result = {}
    seen_ids, seen_prompts = set(), set()
    for name in SPLIT_NAMES:
        if not len(dataset[name]):
            raise ValueError(f"empty release split: {name}")
        rows = []
        for row in dataset[name]:
            if set(row) != {"prompt", "domain", "affordances"}:
                raise ValueError("invalid release columns")
            if any(not isinstance(row[k], str) or not row[k].strip() for k in ("prompt", "domain")):
                raise ValueError("invalid release record")
            labels = row["affordances"]
            if not isinstance(labels, list) or any(not isinstance(x, str) or not x for x in labels):
                raise ValueError("invalid affordance labels")
            if len(set(labels)) != len(labels):
                raise ValueError("duplicate affordance labels")
            prompt_id = compute_content_hash(row["prompt"])
            if prompt_id in seen_ids or row["prompt"] in seen_prompts:
                raise ValueError("duplicate prompt ID or text across release splits")
            seen_ids.add(prompt_id)
            seen_prompts.add(row["prompt"])
            rows.append({**row, "prompt_id": prompt_id, "affordances": sorted(labels)})
        result[name] = sorted(rows, key=lambda r: r["prompt_id"])
    return result


def release_fingerprint(dataset: DatasetDict) -> str:
    return sha256_text(canonical_json(canonical_rows(dataset)))


def file_checksum(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_release(dataset: DatasetDict, manifest: dict[str, Any]) -> dict[str, Any]:
    payload = canonical_rows(dataset)
    if manifest["schema_version"] != 2:
        raise ValueError("unsupported release manifest version")
    if sha256_text(canonical_json(payload)) != manifest["release_fingerprint"]:
        raise ValueError("release content/assignments do not match the frozen manifest")
    if {n: len(r) for n, r in payload.items()} != manifest["split_sizes"]:
        raise ValueError("release split counts do not match the manifest")
    rows, indices = [], {}
    for name, records in payload.items():
        indices[name] = list(range(len(rows), len(rows) + len(records)))
        rows.extend(records)
    assignments = {row["prompt_id"]: name for name, records in payload.items() for row in records}
    if sha256_text(canonical_json(assignments)) != manifest["assignment_fingerprint"]:
        raise ValueError("assignment fingerprint differs from the manifest")
    source_rows = sorted(rows, key=lambda row: row["prompt_id"])
    if sha256_text(canonical_json(source_rows)) != manifest["source_content_fingerprint"]:
        raise ValueError("release does not preserve the complete source content")
    settings = manifest["stratification"]
    report = balance_report(
        rows,
        indices,
        affordance_ids=manifest["affordance_ids"],
        **{key: settings[key] for key in ("max_order", "relative_tolerance", "absolute_tolerance")},
    )
    if not report["passed"]:
        raise ValueError("release does not meet its stratification tolerance")
    return report


def load_validated_release(path: Path) -> tuple[DatasetDict, dict[str, Any]]:
    if not (path / "_SUCCESS").is_file():
        raise ValueError(f"release is incomplete: {path}; package a three-split release first")
    manifest = json.loads((path / "manifest.json").read_text())
    if (path / "_SUCCESS").read_text().strip() != file_checksum(path / "manifest.json"):
        raise ValueError("release manifest changed after packaging")
    for name, checksum in manifest["files"].items():
        if Path(name).name != name or file_checksum(path / name) != checksum:
            raise ValueError(f"release metadata changed after packaging: {name}")
    dataset = load_from_disk(str(path))
    if not isinstance(dataset, DatasetDict):
        raise ValueError("expected a packaged DatasetDict")
    validate_release(dataset, manifest)
    assignments = json.loads((path / "assignments.json").read_text())
    if sha256_text(canonical_json(assignments)) != manifest["assignment_fingerprint"]:
        raise ValueError("saved assignment map differs from the release")
    return dataset, manifest
