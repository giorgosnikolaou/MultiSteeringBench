"""The data-only plan that tells vLLM's engine process which hooks to build.

Coordinators resolve everything model- or method-specific from the steering profile
and method config, then write this plan. The engine process only reads it, so it
needs no profile parsing and imports nothing beyond the standard library and torch.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

PlanMode = Literal["steer", "capture"]
# The engine process finds the plan through this variable when it imports the class.
PLAN_ENV = "MULTISTEER_VLLM_PLAN"


@dataclass(frozen=True)
class PlanSite:
    """One hooked module. ``component == "residual"`` sites read the residual stream."""

    id: str
    module: str
    component: str
    capture: Literal["input", "output"] = "output"


@dataclass(frozen=True)
class RuntimePlan:
    architecture: str
    base_class: str
    hidden_size: str
    mode: PlanMode
    sites: tuple[PlanSite, ...]
    token_scope: Literal["last", "all"] = "last"
    operation: str | None = None
    operation_options: dict[str, Any] = field(default_factory=dict)
    positions: Literal["last", "all"] = "last"

    def __post_init__(self) -> None:
        if self.mode not in ("steer", "capture"):
            raise ValueError(f"unknown runtime mode {self.mode!r}")
        if not self.sites or len({site.id for site in self.sites}) != len(self.sites):
            raise ValueError("a runtime plan needs unique, nonempty sites")
        if self.mode == "steer" and self.operation is None:
            raise ValueError("a steering plan needs an operation")
        if self.token_scope not in ("last", "all") or self.positions not in ("last", "all"):
            raise ValueError("token_scope and positions must be 'last' or 'all'")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:12]

    def write(self, path: Path) -> Path:
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def read(cls, path: str | Path) -> RuntimePlan:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload["sites"] = tuple(PlanSite(**site) for site in payload["sites"])
        return cls(**payload)


__all__ = ["PLAN_ENV", "PlanMode", "PlanSite", "RuntimePlan"]
