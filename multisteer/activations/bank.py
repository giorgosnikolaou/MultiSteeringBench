"""Immutable activation entries, coordinated by a lock per attribute/fingerprint."""

import fcntl
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from multisteer.activations.storage import ActivationDataset
from multisteer.data.datasets.training.contrastive import ContrastivePair
from multisteer.hashing import canonical_json, sha256_text


@dataclass(frozen=True)
class ActivationRequest:
    attribute_id: str
    identity: dict[str, Any]
    pairs: tuple[ContrastivePair, ...]

    @property
    def fingerprint(self) -> str:
        return sha256_text(canonical_json(self.identity))


@dataclass(frozen=True)
class BankResult:
    dataset: ActivationDataset
    status: Literal["reused", "created"]


class ActivationBank:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def path_for(self, request: ActivationRequest) -> Path:
        name = quote(request.attribute_id, safe="")
        if name in ("", ".", ".."):
            raise ValueError("invalid attribute ID")
        return self.root / name / request.fingerprint

    @staticmethod
    def _check_identity(dataset: ActivationDataset, request: ActivationRequest) -> None:
        if canonical_json(dataset.manifest.identity) != canonical_json(request.identity):
            raise ValueError("extraction identity differs from request")

    def lookup(self, request: ActivationRequest) -> ActivationDataset | None:
        path = self.path_for(request)
        if not path.exists():
            return None
        dataset = ActivationDataset(path)
        self._check_identity(dataset, request)
        return dataset

    def ensure(
        self,
        request: ActivationRequest,
        build: Callable[[Path], ActivationDataset],
        *,
        diagnostics: Callable[[Path], None] | None = None,
    ) -> BankResult:
        """Recheck under lock, then publish a complete entry with one atomic rename."""
        path = self.path_for(request)
        path.parent.mkdir(parents=True, exist_ok=True)
        with (path.parent / f".{request.fingerprint}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            existing = self.lookup(request)
            if existing is not None:
                if diagnostics is not None:
                    diagnostics(path)
                return BankResult(existing, "reused")
            with tempfile.TemporaryDirectory(
                prefix=f".{request.fingerprint}.", dir=path.parent
            ) as tmp:
                staged = Path(tmp) / "entry"
                dataset = build(staged)
                if dataset.root != staged:
                    raise ValueError("bank builder must write to its supplied staging directory")
                self._check_identity(dataset, request)
                if diagnostics is not None:
                    diagnostics(staged)
                staged.rename(path)
            return BankResult(ActivationDataset(path), "created")

    def write_run_report(self, report: dict[str, Any], *, output: Path | None = None) -> Path:
        directory = self.root / "_runs" if output is None else output.parent
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".json" if output is None else ".tmp",
            prefix="run-" if output is None else f".{output.name}.",
            dir=directory,
            delete=False,
        ) as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
            temporary = Path(handle.name)
        if output is None:
            return temporary
        temporary.replace(output)
        return output
