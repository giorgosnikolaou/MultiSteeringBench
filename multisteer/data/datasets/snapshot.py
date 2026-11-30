"""Validate source-independent rows and fingerprint their consumed content."""

from collections.abc import Iterable, Mapping
from functools import cached_property
from typing import Any, Literal

from pydantic import Field, ValidationError

from multisteer.core import FrozenModel
from multisteer.data.datasets.models import AffordanceRecord, DatasetConfigError
from multisteer.hashing import canonical_json, compute_content_hash, sha256_text


class DatasetProvenance(FrozenModel):
    source: Literal["local", "huggingface", "memory"]
    path: str
    split: str | None = None
    name: str | None = None
    revision: str | None = None
    format: str | None = None


class DatasetSnapshot(FrozenModel):
    records: tuple[AffordanceRecord, ...] = Field(min_length=1)
    provenance: DatasetProvenance

    @cached_property
    def content_fingerprint(self) -> str:
        return sha256_text(
            canonical_json(
                [
                    {
                        "prompt_id": record.prompt_id,
                        "prompt": record.prompt,
                        "domain": record.domain,
                        "affordances": sorted(record.affordances),
                    }
                    for record in sorted(self.records, key=lambda record: record.prompt_id)
                ]
            )
        )


def validate_rows(
    rows: Iterable[Mapping[str, Any]], *, provenance: DatasetProvenance
) -> DatasetSnapshot:
    """Accept additional columns, but never coerce malformed public fields."""
    records = []
    seen: dict[str, int] = {}
    for index, row in enumerate(rows):
        prefix = f"{provenance.path}: row {index}"
        if not isinstance(row, Mapping):
            raise DatasetConfigError(f"{prefix}: expected an object")
        for field in ("prompt", "domain"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise DatasetConfigError(f"{prefix}: {field} must be a nonempty string")
        labels = row.get("affordances")
        if not isinstance(labels, list) or any(
            not isinstance(label, str) or not label.strip() for label in labels
        ):
            raise DatasetConfigError(f"{prefix}: affordances must be a list of nonempty strings")
        prompt_id = compute_content_hash(row["prompt"])
        if prompt_id in seen:
            raise DatasetConfigError(
                f"{prefix}: duplicate prompt (first seen at row {seen[prompt_id]})"
            )
        seen[prompt_id] = index
        try:
            records.append(
                AffordanceRecord(
                    prompt_id=prompt_id,
                    prompt=row["prompt"],
                    domain=row["domain"],
                    affordances=labels,
                )
            )
        except ValidationError as exc:
            raise DatasetConfigError(f"{prefix}: {exc}") from exc
    if not records:
        raise DatasetConfigError(f"{provenance.path}: selected input is empty")
    return DatasetSnapshot(
        records=tuple(sorted(records, key=lambda record: record.prompt_id)), provenance=provenance
    )
