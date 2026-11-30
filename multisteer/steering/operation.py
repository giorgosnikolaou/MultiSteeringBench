"""Graph-safe steering edits shared by the vLLM runtime and the Transformers hooks.

An operation edits one site's packed ``[tokens, width]`` activations using only
tensors held in fixed-shape buffers. The vLLM runtime allocates each buffer once,
with spare capacity where a request can vary in size, so CUDA graphs and compiled
code keep reading the same memory while :meth:`SteeringOperation.load` replaces
its contents between generation calls. The Transformers hooks build the same
operations at exact sizes, so every method's arithmetic is written exactly once.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn


class SteeringOperation(nn.Module):
    """One site's edit; ``forward`` must use only tensor ops on registered buffers.

    Subclasses take the activation ``width`` first and keyword capacities after it, and
    list in ``width_dims`` which dimension of each buffer must equal that width.
    """

    width: int
    width_dims: dict[str, int] = {}

    def forward(self, activation: Tensor, mask: Tensor, counts: Tensor) -> Tensor:
        """Return edited ``[tokens, width]`` values in the activation's dtype.

        ``mask`` marks the steered tokens and ``counts`` holds, for every token, how many
        tokens of the same sequence are steered in this forward pass. Only operations
        that average over a sequence use them; callers apply the mask to the result.
        """
        raise NotImplementedError

    @torch.no_grad()
    def clear(self) -> None:
        """Reset to the neutral state. Subclasses override for nonzero neutral values."""
        for buffer in self.buffers():
            buffer.zero_()

    @torch.no_grad()
    def load(self, state: Mapping[str, Any]) -> None:
        """Clear, then copy each value into the leading slice of the named buffer."""
        self.clear()
        for name, value in state.items():
            target = getattr(self, name, None)
            if not isinstance(target, Tensor):
                raise ValueError(f"{type(self).__name__} has no buffer {name!r}")
            value = torch.as_tensor(value)
            if value.ndim != target.ndim or any(
                size > capacity for size, capacity in zip(value.shape, target.shape, strict=True)
            ):
                raise ValueError(
                    f"{type(self).__name__}.{name}: value shape {tuple(value.shape)} "
                    f"exceeds capacity {tuple(target.shape)}"
                )
            if name in self.width_dims and value.shape[self.width_dims[name]] != self.width:
                raise ValueError(
                    f"activation width {self.width} does not match {type(self).__name__}."
                    f"{name} width {value.shape[self.width_dims[name]]}"
                )
            region = target[tuple(slice(0, size) for size in value.shape)]
            region.copy_(value.to(device=target.device, dtype=target.dtype))


def apply_operation(operation: SteeringOperation, activation: Tensor, token_mask: Tensor) -> Tensor:
    """Run an operation on batched ``[..., width]`` activations with a ``[...]`` mask.

    The Transformers hooks use this; ``counts`` is the number of masked tokens in each
    batch row, matching the vLLM runtime's per-sequence count. The caller applies the
    mask to the result, as the vLLM runtime does.
    """
    width = activation.shape[-1]
    if token_mask.shape != activation.shape[:-1]:
        # Callers may pass a mask for the whole prefix; only per-token operations accept it.
        token_mask = torch.ones(activation.shape[:-1], dtype=torch.bool, device=activation.device)
    counts = token_mask.sum(dim=-1, keepdim=True).expand_as(token_mask).to(torch.float32)
    edited = operation(activation.reshape(-1, width), token_mask.reshape(-1), counts.reshape(-1))
    return edited.reshape(activation.shape)


__all__ = ["SteeringOperation", "apply_operation"]
