"""Shared persistence for a method's named tensors and JSON metadata."""

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor


def save_method(
    path: Path | str, tensors: Mapping[str, Tensor], manifest: Mapping[str, Any]
) -> None:
    """Publish a complete artifact atomically, refusing existing destinations."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"method artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as temporary:
        staged = Path(temporary) / "method"
        staged.mkdir()
        save_file(
            {key: value.detach().cpu().contiguous().clone() for key, value in tensors.items()},
            staged / "tensors.safetensors",
        )
        (staged / "manifest.json").write_text(
            json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        staged.rename(path)


def load_method(
    path: Path | str, *, device: str | torch.device = "cpu"
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    return load_file(path / "tensors.safetensors", device=str(device)), manifest
