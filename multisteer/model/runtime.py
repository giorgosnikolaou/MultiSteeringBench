"""Persistent steering and capture hooks inside config-generated native vLLM classes.

One hook type reads every site the same way for both purposes, so a method edits
exactly the tensor its activations were captured from:

* ``component: residual`` output sites are the residual stream. vLLM decoder layers
  return ``(delta, residual)`` and the stream is their sum; a plain tensor output is
  the stream itself. Edited tokens are written back as ``(stream', 0)``, which the
  next fused add-norm reads as exactly ``stream'``.
* Other output sites are the leading tensor of the output (e.g. a fused RMSNorm's
  normalized hidden states). Input sites are the first positional argument.

Steering plans run inside vLLM's compiled graphs: every edit reads fixed buffers and
the per-step token mask is prepared outside the compiled model. Capture plans run
eagerly and record per-request activations keyed by the request's token IDs.
"""

from __future__ import annotations

import importlib
import inspect
from functools import reduce
from typing import Any

import torch
from torch import Tensor, nn

from multisteer.model.plan import PlanSite, RuntimePlan
from multisteer.steering.operation import SteeringOperation


def import_object(target: str) -> Any:
    module, _, name = target.partition(":")
    return reduce(getattr, name.split("."), importlib.import_module(module))


def _boundaries() -> Tensor | None:
    """``query_start_loc`` of the current forward pass, or ``None`` for dummy runs."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, list):
        raise RuntimeError("vLLM dual-batch overlap is not supported by steering")
    if not metadata:
        return None
    # Every attention layer shares the batch layout; any layer's metadata describes it.
    return next(iter(metadata.values())).query_start_loc


class TokenSelection(nn.Module):
    """The packed tokens to steer in this forward pass and per-sequence counts."""

    def __init__(self, capacity: int, token_scope: str, device: torch.device) -> None:
        super().__init__()
        self.token_scope = token_scope
        self.register_buffer("mask", torch.zeros(capacity, device=device), persistent=False)
        self.register_buffer("counts", torch.ones(capacity, device=device), persistent=False)
        self.register_buffer("indices", torch.arange(capacity, device=device), persistent=False)

    @torch.no_grad()
    def prepare(self, boundaries: Tensor | None) -> None:
        if boundaries is None:
            # Profiling and warm-up passes carry no request layout.
            self.mask.fill_(1)
            self.counts.fill_(1)
            return
        if self.token_scope == "all":
            self.mask.copy_((self.indices < boundaries[-1]).to(dtype=self.mask.dtype))
            lengths = boundaries[1:] - boundaries[:-1]
            sequence = torch.searchsorted(
                boundaries[1:].contiguous(), self.indices.to(boundaries.dtype), right=True
            ).clamp_max(lengths.numel() - 1)
            self.counts.copy_(lengths[sequence].to(dtype=self.counts.dtype))
            return
        starts = boundaries[:-1]
        ends = boundaries[1:] - 1
        valid = ends >= starts
        last = torch.where(valid, ends, torch.zeros_like(ends)).to(dtype=torch.long)
        self.mask.zero_().scatter_add_(0, last, valid.to(dtype=self.mask.dtype)).clamp_max_(1)
        self.counts.fill_(1)


class SiteHook(nn.Module):
    """Read one configured site; either edit it in place or record it."""

    def __init__(
        self,
        site: PlanSite,
        tokens: TokenSelection,
        operation: SteeringOperation | None,
    ) -> None:
        super().__init__()
        self.site_id = site.id
        self.residual = site.component == "residual" and site.capture == "output"
        self.tokens = tokens
        self.operation = operation
        if operation is not None:
            self.register_buffer(
                "enabled",
                torch.zeros((), dtype=torch.bool, device=tokens.mask.device),
                persistent=False,
            )
        self.capture_rows: Tensor | None = None
        self.captured: Tensor | None = None

    def _edit(self, value: Tensor) -> tuple[Tensor, Tensor]:
        assert self.operation is not None
        count = value.shape[0]
        mask = (self.tokens.mask[:count] > 0) & self.enabled
        edited = self.operation(value, mask, self.tokens.counts[:count])
        return mask.unsqueeze(-1), edited

    def _capture(self, value: Tensor) -> None:
        if self.capture_rows is not None:
            self.captured = value.index_select(0, self.capture_rows)

    def output_hook(self, _module: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
        stream = (
            self.residual
            and isinstance(output, tuple)
            and len(output) >= 2
            and isinstance(output[1], Tensor)
        )
        if isinstance(output, Tensor):
            value = output
        elif isinstance(output, tuple) and output and isinstance(output[0], Tensor):
            value = output[0] + output[1] if stream else output[0]
        else:
            raise TypeError(f"{self.site_id}: expected a tensor or a tuple with a leading tensor")
        if self.operation is None:
            self._capture(value)
            return None
        keep, edited = self._edit(value)
        if isinstance(output, Tensor):
            return torch.where(keep, edited, output)
        if stream:
            delta, residual = output[0], output[1]
            return (
                torch.where(keep, edited, delta),
                torch.where(keep, torch.zeros_like(residual), residual),
                *output[2:],
            )
        return (torch.where(keep, edited, output[0]), *output[1:])

    def input_hook(self, _module: nn.Module, args: tuple[Any, ...]) -> Any:
        if not args or not isinstance(args[0], Tensor):
            raise TypeError(f"{self.site_id}: expected a leading positional tensor input")
        if self.operation is None:
            self._capture(args[0])
            return None
        keep, edited = self._edit(args[0])
        return (torch.where(keep, edited, args[0]), *args[1:])


def _resolve(value: Any, path: str) -> Any:
    return reduce(getattr, path.split("."), value)


class SteeringMixin:
    _multisteer_plan: RuntimePlan

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        vllm_config = kwargs.get("vllm_config")
        super().__init__(*args, **kwargs)
        plan = self._multisteer_plan
        width = _resolve(self, plan.hidden_size)
        if not isinstance(width, int) or width < 1:
            raise ValueError("configured vLLM hidden_size path did not resolve to an integer")
        capacity = 4096
        if vllm_config is not None:
            capacity = vllm_config.scheduler_config.max_num_batched_tokens
        operation_class = import_object(plan.operation) if plan.mode == "steer" else None
        device = next(self.parameters()).device  # type: ignore[attr-defined]
        tokens = TokenSelection(capacity, plan.token_scope, device)
        hooks = nn.ModuleDict()
        handles = []
        for index, site in enumerate(plan.sites):
            target = self.get_submodule(site.module)  # type: ignore[attr-defined]
            reference = next(target.parameters(), None)
            if reference is None:
                raise ValueError(f"{site.id}: target module has no tensor to infer device/dtype")
            operation = None
            if operation_class is not None:
                operation = operation_class(
                    width,
                    dtype=reference.dtype,
                    device=reference.device,
                    **plan.operation_options,
                )
                operation.clear()
            hook = SiteHook(site, tokens, operation)
            hooks[f"site_{index}"] = hook
            if site.capture == "input":
                handles.append(target.register_forward_pre_hook(hook.input_hook))
            else:
                handles.append(target.register_forward_hook(hook.output_hook))
        self._multisteer_tokens = tokens
        self._multisteer_hooks = hooks
        self._multisteer_handles = handles
        self._multisteer_capturing = False
        self._multisteer_captures: dict[tuple[int, ...], list[dict[str, Tensor]]] = {}

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        boundaries = _boundaries()
        if self._multisteer_plan.mode == "steer":
            self._multisteer_tokens.prepare(boundaries)
            return super().forward(*args, **kwargs)  # type: ignore[misc]
        if not self._multisteer_capturing or boundaries is None:
            return super().forward(*args, **kwargs)  # type: ignore[misc]
        return self._multisteer_capture_forward(boundaries, args, kwargs)

    def _multisteer_capture_forward(
        self, boundaries: Tensor, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        offsets = boundaries.tolist()
        bounds = zip(offsets[:-1], offsets[1:], strict=True)
        segments = [(start, end) for start, end in bounds if end > start]
        if self._multisteer_plan.positions == "last":
            rows = torch.tensor([end - 1 for _, end in segments], device=boundaries.device)
        else:
            rows = torch.arange(offsets[-1], device=boundaries.device)
        hooks = list(self._multisteer_hooks.values())
        for hook in hooks:
            hook.capture_rows, hook.captured = rows, None
        try:
            output = super().forward(*args, **kwargs)  # type: ignore[misc]
            input_ids = kwargs.get("input_ids", args[0] if args else None)
            if input_ids is None:
                raise RuntimeError("activation capture requires token IDs")
            tokens = input_ids[: offsets[-1]].tolist()
            values = {}
            for hook in hooks:
                if hook.captured is None:
                    raise RuntimeError(f"{hook.site_id}: site did not run in this forward pass")
                values[hook.site_id] = hook.captured.cpu()
        finally:
            for hook in hooks:
                hook.capture_rows, hook.captured = None, None
        for row, (start, end) in enumerate(segments):
            if self._multisteer_plan.positions == "last":
                record = {site_id: value[row] for site_id, value in values.items()}
            else:
                record = {site_id: value[start:end] for site_id, value in values.items()}
            self._multisteer_captures.setdefault(tuple(tokens[start:end]), []).append(record)
        return output


@torch.no_grad()
def configure(model: nn.Module, states: dict[str, dict[str, Any]]) -> list[str]:
    """Load per-site operation states; every other site becomes a pass-through."""
    hooks = {hook.site_id: hook for hook in model._multisteer_hooks.values()}  # type: ignore[attr-defined]
    if unknown := states.keys() - hooks.keys():
        raise ValueError(f"steering state names sites outside the runtime plan: {sorted(unknown)}")
    for site_id, hook in hooks.items():
        if site_id in states:
            hook.operation.load(states[site_id])
            hook.enabled.fill_(True)
        else:
            hook.operation.clear()
            hook.enabled.fill_(False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return sorted(states)


def set_capturing(model: nn.Module, enabled: bool) -> None:
    model._multisteer_captures = {}  # type: ignore[attr-defined]
    model._multisteer_capturing = enabled  # type: ignore[attr-defined]


def take_captures(model: nn.Module) -> dict[tuple[int, ...], list[dict[str, Tensor]]]:
    captures = model._multisteer_captures  # type: ignore[attr-defined]
    model._multisteer_captures = {}  # type: ignore[attr-defined]
    return captures


def create_steered_model(base_class: type[nn.Module], plan: RuntimePlan) -> type[nn.Module]:
    """Generate a native vLLM subclass without copying its implementation."""

    def initialize(self: SteeringMixin, *args: Any, **kwargs: Any) -> None:
        SteeringMixin.__init__(self, *args, **kwargs)

    # vLLM distinguishes its constructor contract by introspection; keep the native one.
    initialize.__signature__ = inspect.signature(base_class.__init__)  # type: ignore[attr-defined]
    return type(
        f"Steered{base_class.__name__}_{plan.digest}",
        (SteeringMixin, base_class),
        {"__init__": initialize, "__module__": __name__, "_multisteer_plan": plan},
    )


__all__ = [
    "SiteHook",
    "SteeringMixin",
    "TokenSelection",
    "configure",
    "create_steered_model",
    "import_object",
    "set_capturing",
    "take_captures",
]
