"""Disk-backed datasets for paired activation records."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import batched, groupby
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.utils.data import Dataset

from multisteer.activations.models import (
    ActivationArtifactManifest,
    ActivationRecord,
    ActivationSite,
    ActivationSiteBatch,
)
from multisteer.data.datasets.training.contrastive import ContrastivePair

_MANIFEST = "manifest.json"
_RECORDS = "records.jsonl"


@dataclass(frozen=True, slots=True)
class _StoredActivationRecord:
    source: ContrastivePair
    shard: str
    row: int
    positive_length: int | None
    negative_length: int | None
    positive_prompt_tokens: int | None
    negative_prompt_tokens: int | None
    positive_response: str | None
    negative_response: str | None


def _stack(tensors: list[Tensor]) -> Tensor:
    """Stack per-record site tensors, right-padding variable-length [T, hidden] ones."""

    if tensors[0].dim() == 1:
        return torch.stack(tensors)
    width = max(tensor.shape[0] for tensor in tensors)
    return torch.stack(
        [torch.nn.functional.pad(tensor, (0, 0, 0, width - tensor.shape[0])) for tensor in tensors]
    )


class ActivationDataset(Dataset[ActivationRecord]):
    """An activation artifact that can be constructed from a record stream or loaded."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.manifest = ActivationArtifactManifest.model_validate_json(
            (self.root / _MANIFEST).read_text(encoding="utf-8")
        )
        with (self.root / _RECORDS).open(encoding="utf-8") as handle:
            self._records = tuple(
                _StoredActivationRecord(
                    source=ContrastivePair.model_validate(item["source"]),
                    shard=item["shard"],
                    row=item["row"],
                    positive_length=item.get("positive_length"),
                    negative_length=item.get("negative_length"),
                    positive_prompt_tokens=item.get("positive_prompt_tokens"),
                    negative_prompt_tokens=item.get("negative_prompt_tokens"),
                    positive_response=item.get("positive_response"),
                    negative_response=item.get("negative_response"),
                )
                for line in handle
                if line.strip()
                for item in (json.loads(line),)
            )
        self._cached_shard: str | None = None
        self._cached_tensors: dict[str, Tensor] = {}

    @classmethod
    def from_records(
        cls,
        root: Path | str,
        records: Iterable[ActivationRecord],
        *,
        model_id: str,
        dataset_fingerprint: str,
        attribute_id: str,
        provenance: dict[str, Any],
        identity: dict[str, Any] | None = None,
        contrastive_seed: int,
        sites: Sequence[ActivationSite],
        shard_size: int = 1024,
        positions: Literal["last", "all"] = "last",
        response_tokens: int = 0,
    ) -> ActivationDataset:
        """Stream records into bounded shards and return the resulting dataset."""

        if shard_size <= 0:
            raise ValueError("shard_size must be positive")
        path = Path(root)
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f"activation artifact already exists: {path}")
        path.mkdir(parents=True, exist_ok=True)

        sites = tuple(sites)
        site_ids = {site.id for site in sites}
        if len(site_ids) != len(sites):
            raise ValueError("activation site IDs must be unique")
        shards: list[str] = []
        seen_pairs: set[tuple[str, str, str]] = set()
        with (path / _RECORDS).open("w", encoding="utf-8") as metadata:
            for shard_index, shard_records in enumerate(batched(records, shard_size)):
                for record in shard_records:
                    if record.source.attribute_id != attribute_id:
                        raise ValueError("an activation entry must contain exactly one attribute")
                    if record.source.key in seen_pairs:
                        raise ValueError(f"duplicate contrastive pair {record.source.key!r}")
                    seen_pairs.add(record.source.key)
                    if set(record.positive_activations) != site_ids:
                        raise ValueError(
                            f"activation sites do not match manifest for {record.source.key!r}"
                        )

                shard_name = f"tensors-{shard_index:05d}.safetensors"
                tensors = {
                    f"positive.{site.id}": _stack(
                        [record.positive_activations[site.id] for record in shard_records]
                    )
                    .detach()
                    .cpu()
                    .contiguous()
                    for site in sites
                }
                tensors.update(
                    {
                        f"negative.{site.id}": _stack(
                            [record.negative_activations[site.id] for record in shard_records]
                        )
                        .detach()
                        .cpu()
                        .contiguous()
                        for site in sites
                    }
                )
                save_file(tensors, path / shard_name)
                shards.append(shard_name)
                for row, record in enumerate(shard_records):
                    entry: dict[str, object] = {
                        "source": record.source.model_dump(mode="json"),
                        "shard": shard_name,
                        "row": row,
                    }
                    positive = next(iter(record.positive_activations.values()))
                    if positive.dim() == 2:
                        entry["positive_length"] = positive.shape[0]
                        entry["negative_length"] = next(
                            iter(record.negative_activations.values())
                        ).shape[0]
                        entry["positive_prompt_tokens"] = record.positive_prompt_tokens
                        entry["negative_prompt_tokens"] = record.negative_prompt_tokens
                    if record.positive_response is not None:
                        entry["positive_response"] = record.positive_response
                    if record.negative_response is not None:
                        entry["negative_response"] = record.negative_response
                    metadata.write(json.dumps(entry, sort_keys=True) + "\n")

        if not seen_pairs:
            raise ValueError("cannot store an empty activation dataset")
        manifest = ActivationArtifactManifest(
            model_id=model_id,
            dataset_fingerprint=dataset_fingerprint,
            attribute_id=attribute_id,
            provenance=provenance,
            identity=identity or {},
            record_count=len(seen_pairs),
            contrastive_seed=contrastive_seed,
            positions=positions,
            response_tokens=response_tokens,
            sites=sites,
            shards=tuple(shards),
        )
        (path / _MANIFEST).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return cls(path)

    def __len__(self) -> int:
        return len(self._records)

    def activation_width(self, site_id: str) -> int:
        """Read one site's hidden width from safetensors metadata without loading it."""

        if site_id not in {site.id for site in self.manifest.sites}:
            raise KeyError(f"unknown activation site {site_id!r}")
        if not self.manifest.shards:
            raise ValueError("activation manifest has no tensor shards")
        with safe_open(
            self.root / self.manifest.shards[0], framework="pt", device="cpu"
        ) as tensors:
            shape = tensors.get_slice(f"positive.{site_id}").get_shape()
        if len(shape) < 2 or shape[-1] <= 0:
            raise ValueError(f"activation site {site_id!r} has invalid tensor shape {shape}")
        return shape[-1]

    @property
    def sources(self) -> tuple[ContrastivePair, ...]:
        """Return record provenance without loading any activation tensor shards."""

        return tuple(record.source for record in self._records)

    def iter_site_batches(
        self, site_id: str, *, device: str | torch.device = "cpu"
    ) -> Iterator[ActivationSiteBatch]:
        """Read one site's tensors per shard; last-token banks get a singleton token axis."""
        for shard, group in groupby(self._records, key=lambda record: record.shard):
            records = tuple(group)
            rows = torch.tensor([record.row for record in records], device=device)
            with safe_open(self.root / shard, framework="pt", device=str(device)) as tensors:
                positive = tensors.get_tensor(f"positive.{site_id}")[rows]
                negative = tensors.get_tensor(f"negative.{site_id}")[rows]
            if self.manifest.positions == "last":
                positive, negative = positive[:, None], negative[:, None]
                positive_lengths = negative_lengths = torch.ones(
                    len(records), dtype=torch.long, device=device
                )
            else:
                positive_lengths = torch.tensor(
                    [record.positive_length for record in records], device=device
                )
                negative_lengths = torch.tensor(
                    [record.negative_length for record in records], device=device
                )
            yield ActivationSiteBatch(positive, negative, positive_lengths, negative_lengths)

    def _iter_prompt_last_batches(
        self,
        site_id: str,
        branch: Literal["positive", "negative"],
        *,
        device: str | torch.device = "cpu",
    ) -> Iterator[tuple[tuple[ContrastivePair, ...], Tensor]]:
        for shard, group in groupby(self._records, key=lambda record: record.shard):
            records = tuple(group)
            rows = torch.tensor([record.row for record in records], device=device)
            with safe_open(self.root / shard, framework="pt", device=str(device)) as tensors:
                activations = tensors.get_tensor(f"{branch}.{site_id}")[rows]
            if self.manifest.positions == "all":
                positions = torch.tensor(
                    [
                        (
                            getattr(record, f"{branch}_prompt_tokens")
                            if getattr(record, f"{branch}_prompt_tokens") is not None
                            else getattr(record, f"{branch}_length")
                        )
                        - 1
                        for record in records
                    ],
                    device=device,
                )
                activations = activations[torch.arange(len(records), device=device), positions]
            yield tuple(record.source for record in records), activations

    def iter_positive_prompt_last_batches(
        self, site_id: str, *, device: str | torch.device = "cpu"
    ) -> Iterator[tuple[tuple[ContrastivePair, ...], Tensor]]:
        """Read one positive site sequentially and select each record's final prompt token."""

        yield from self._iter_prompt_last_batches(site_id, "positive", device=device)

    def iter_negative_prompt_last_batches(
        self, site_id: str, *, device: str | torch.device = "cpu"
    ) -> Iterator[tuple[tuple[ContrastivePair, ...], Tensor]]:
        """Read one negative site sequentially and select each record's final prompt token."""

        yield from self._iter_prompt_last_batches(site_id, "negative", device=device)

    def __getitem__(self, index: int) -> ActivationRecord:
        stored = self._records[index]
        if stored.shard != self._cached_shard:
            self._cached_tensors = load_file(self.root / stored.shard, device="cpu")
            self._cached_shard = stored.shard

        def branch(prefix: str, length: int | None) -> dict[str, Tensor]:
            rows = {
                site.id: self._cached_tensors[f"{prefix}.{site.id}"][stored.row]
                for site in self.manifest.sites
            }
            if length is None:
                return rows
            return {site_id: tensor[:length] for site_id, tensor in rows.items()}

        return ActivationRecord.model_construct(
            source=stored.source,
            positive_activations=branch("positive", stored.positive_length),
            negative_activations=branch("negative", stored.negative_length),
            positive_prompt_tokens=stored.positive_prompt_tokens,
            negative_prompt_tokens=stored.negative_prompt_tokens,
            positive_response=stored.positive_response,
            negative_response=stored.negative_response,
        )


__all__ = ["ActivationDataset"]
