"""Typed readers and atomic writers for durable affordance artifacts."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter, ValidationError


def read_jsonl[T](path: Path, record_type: type[T]) -> list[T]:
    """Read and validate one JSON Lines artifact with line-aware errors."""

    path = Path(path)
    if not path.exists():
        return []
    adapter = TypeAdapter(record_type)
    records: list[T] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(adapter.validate_json(line))
        except ValidationError as error:
            raise ValueError(f"{path}:{line_number}: invalid record: {error}") from error
    return records


def write_json(path: Path, value: object) -> None:
    """Atomically write one indented JSON document."""

    content = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    _atomic_write(Path(path), content)


def write_jsonl(path: Path, values: Iterable[BaseModel | dict[str, Any]]) -> None:
    """Atomically write model or mapping records in JSON Lines format."""

    lines = [
        json.dumps(
            value.model_dump(mode="json") if isinstance(value, BaseModel) else value,
            ensure_ascii=False,
            sort_keys=True,
        )
        for value in values
    ]
    _atomic_write(Path(path), "" if not lines else "\n".join(lines) + "\n")


def write_text(path: Path, content: str) -> None:
    """Atomically write a UTF-8 text artifact."""

    _atomic_write(Path(path), content)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


__all__ = ["read_jsonl", "write_json", "write_jsonl", "write_text"]
