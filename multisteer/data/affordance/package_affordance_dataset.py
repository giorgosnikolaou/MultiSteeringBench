"""Package annotated affordance prompts into the public benchmark dataset."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import hydra
import yaml
from datasets import Dataset, DatasetDict
from omegaconf import DictConfig, OmegaConf

from multisteer.data.affordance.annotation.schemas import AnnotatedCandidate
from multisteer.data.affordance.core.artifacts import read_jsonl, write_json, write_text
from multisteer.data.datasets.release import file_checksum, release_fingerprint, validate_release
from multisteer.data.datasets.stratification import (
    ALGORITHM_VERSION,
    render_balance_report,
    stratify,
)
from multisteer.data.datasets.training.base import AffordanceRecord, PromptCompatibility
from multisteer.hashing import canonical_json, compute_content_hash, sha256_text

LOGGER = logging.getLogger(__name__)


def render_package_report(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = ["# Packaged Affordance Dataset", "", f"prompts: {len(rows)}", ""]
    domains = Counter(row["domain"] for row in rows)
    labels = Counter(label for row in rows for label in row["affordances"])
    lines += [f"{'domain':<28} prompts"] + [f"{d:<28} {c}" for d, c in domains.most_common()]
    lines += ["", f"{'affordance label':<28} prompts"]
    lines += [f"{label:<28} {count}" for label, count in labels.most_common()]
    lines += ["", "samples:"] + [f"  - {row['prompt']}" for row in rows[:5]]
    return "\n".join(lines) + "\n"


def package_dataset(
    annotated_candidates_path: Path,
    output: Path,
    *,
    metadata: dict[str, Any],
    stratification: dict[str, Any],
    affordance_ids: list[str],
    attributes: dict[str, Any] | None = None,
    coverage_report_path: Path | None = None,
    license_id: str | None = None,
) -> DatasetDict:
    """Freeze a validated three-split release; failed balance leaves diagnostics only."""

    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"packaged dataset already exists: {output}")
    annotated = read_jsonl(annotated_candidates_path, AnnotatedCandidate)
    if not annotated:
        raise ValueError(f"no annotated candidates found at {annotated_candidates_path}")
    if any(
        item.candidate.content_hash != compute_content_hash(item.candidate.prompt)
        for item in annotated
    ):
        raise ValueError("candidate content hash does not match its prompt")
    # Prompt identity is stable; stratified membership is frozen per release.
    records = sorted(
        (
            AffordanceRecord(
                prompt_id=item.candidate.content_hash,
                prompt=item.candidate.prompt,
                domain=item.domain,
                affordances=frozenset(item.affordances),
            )
            for item in annotated
        ),
        key=lambda record: record.prompt_id,
    )
    if len({record.prompt_id for record in records}) != len(records):
        raise ValueError("annotated candidates contain duplicate prompt texts")
    dataset = Dataset.from_list(
        [
            {
                "prompt_id": record.prompt_id,
                "prompt": record.prompt,
                "domain": record.domain,
                "affordances": sorted(record.affordances),
            }
            for record in records
        ]
    )
    rows = dataset.to_list()
    LOGGER.info("Stratifying %d prompts through order %s", len(rows), stratification["max_order"])
    indices, report = stratify(rows, affordance_ids=affordance_ids, **stratification)
    release = DatasetDict(
        {
            name: dataset.select(selected).remove_columns("prompt_id")
            for name, selected in indices.items()
        }
    )
    report["attribute_availability"] = {
        name: {
            attribute_id: sum(
                PromptCompatibility.model_validate(spec.get("prompt_compatibility", {})).accepts(
                    frozenset(row["affordances"]), domain=row["domain"]
                )
                for row in split
            )
            for attribute_id, spec in (attributes or {}).items()
        }
        for name, split in release.items()
    }
    coverage_source = None
    report["generation_coverage"] = []
    if coverage_report_path is not None and coverage_report_path.is_file():
        coverage_source = file_checksum(coverage_report_path)
        coverage = json.loads(coverage_report_path.read_text())
        for constraint in coverage["constraints"]:
            labels = set(constraint["affordances"])
            for name, split in release.items():
                required = math.ceil(len(split) * constraint["minimum_probability"])
                actual = sum(labels <= set(row["affordances"]) for row in split)
                report["generation_coverage"].append(
                    {
                        "split": name,
                        "affordances": sorted(labels),
                        "required": required,
                        "actual": actual,
                        "deficit": max(0, required - actual),
                    }
                )
    write_json(output / "balance-report.json", report)
    write_text(
        output / "balance-report.txt",
        render_balance_report(report)
        + "\nATTRIBUTE AVAILABILITY\n"
        + json.dumps(report["attribute_availability"], indent=2)
        + "\nGENERATION COVERAGE DEFICITS\n"
        + json.dumps([c for c in report["generation_coverage"] if c["deficit"]], indent=2)
        + "\n",
    )
    if not report["passed"]:
        raise ValueError(
            f"stratification tolerance failed; inspect {output / 'balance-report.txt'}"
        )
    starved = [
        (name, attribute)
        for name, counts in report["attribute_availability"].items()
        for attribute, count in counts.items()
        if count == 0
    ]
    if starved:
        raise ValueError(f"steering attributes have no compatible prompts: {starved}")
    assignments = {
        rows[i]["prompt_id"]: name for name, selected in indices.items() for i in selected
    }
    write_json(output / "assignments.json", assignments)
    write_text(output / "report.txt", render_package_report(rows))
    manifest = {
        "schema_version": 2,
        "dataset": metadata,
        "algorithm": ALGORITHM_VERSION,
        "stratification": stratification,
        "affordance_ids": sorted(affordance_ids),
        "source_checksum": file_checksum(annotated_candidates_path),
        "source_content_fingerprint": sha256_text(canonical_json(rows)),
        "generation_coverage_checksum": coverage_source,
        "release_fingerprint": release_fingerprint(release),
        "assignment_fingerprint": sha256_text(canonical_json(assignments)),
        "split_sizes": report["sizes"],
        "license": license_id,
        "dependencies": {
            name: version(name) for name in ("datasets", "numpy", "scipy", "huggingface-hub")
        },
    }
    card_metadata: dict[str, Any] = {
        "language": [metadata.get("language", "en")],
        "configs": [
            {
                "config_name": "default",
                "data_files": [
                    {"split": name, "path": f"data/{name}-*.parquet"} for name in release
                ],
            }
        ],
    }
    if license_id:
        card_metadata["license"] = license_id
    card = "---\n" + yaml.safe_dump(card_metadata, sort_keys=False) + "---\n\n"
    card += (
        f"# {metadata.get('name', 'Affordance Dataset')} {metadata['version']}\n\n"
        "An English prompt bank annotated for intrinsic prompt affordances. "
        "Prompts are generated, validated, and annotated by the repository's API pipeline; "
        "this release uses its canonical selected annotated candidates. "
        "Labels describe compatibility, not instructions to steer a model.\n\n"
        "Fields: `prompt` (text), `domain` (label), and "
        "`affordances` (list of positive affordance labels). "
        "The benchmark derives prompt IDs internally from normalized text; "
        "IDs are not stored as a dataset column.\n\n"
        f"Split sizes: {report['sizes']}. Seed: {stratification['seed']}. "
        f"Joint stratification covers orders 1–{stratification['max_order']}; "
        "domains are balanced secondarily. A conjunction permits additional labels. "
        "Integer rounding and rare combinations prevent perfect proportional balance. "
        "See `balance-report.json` for every target, actual count, tolerance, "
        "generation coverage deficit, and attribute availability count.\n\n"
        "Assignments are frozen for this release. Rebuilding on changed data can move "
        "prompts between splits. `manifest.json` records content and assignment fingerprints, "
        "configuration, and dependency versions. Exact duplicate texts are rejected; "
        "semantic near-duplicate separation is not guaranteed.\n\n"
        + (
            f"License: {license_id}.\n"
            if license_id
            else "License: not specified by the dataset owner.\n"
        )
    )
    write_text(output / "README.md", card)
    manifest["files"] = {
        name: file_checksum(output / name)
        for name in (
            "assignments.json",
            "balance-report.json",
            "balance-report.txt",
            "report.txt",
            "README.md",
        )
    }
    validate_release(release, manifest)
    release.save_to_disk(str(output))
    write_json(output / "manifest.json", manifest)
    write_text(output / "_SUCCESS", file_checksum(output / "manifest.json") + "\n")
    LOGGER.info("Packaged %s; fingerprint=%s", report["sizes"], manifest["release_fingerprint"])
    return release


@hydra.main(
    version_base=None,
    config_path="../../../configs",
    config_name="affordance/package_affordance_dataset",
)
def main(cfg: DictConfig) -> None:
    package_dataset(
        Path(str(cfg.storage.annotated_candidates_path)),
        Path(str(cfg.storage.dataset_root)) / "hf",
        metadata=OmegaConf.to_container(cfg.dataset, resolve=True),
        stratification=OmegaConf.to_container(cfg.release_splits, resolve=True),
        affordance_ids=[value.id for value in cfg.ontology.affordances.values()],
        attributes=OmegaConf.to_container(cfg.catalog.attributes, resolve=True),
        coverage_report_path=Path(str(cfg.storage.generation_root)) / "coverage-report.json",
        license_id=cfg.license,
    )


if __name__ == "__main__":
    main()
