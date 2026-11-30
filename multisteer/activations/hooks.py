"""Persistent, explicitly targeted activation hooks."""

from __future__ import annotations

from collections.abc import Sequence
from types import TracebackType
from typing import cast

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle
from transformers import PreTrainedModel

from multisteer.activations.models import ActivationSite


def activation_tensor(output: object) -> Tensor:
    """The hidden-state tensor in a forward output (element 0 of tuple outputs)."""

    if isinstance(output, tuple):
        return cast(Tensor, output[0])
    return cast(Tensor, output)


def _captured_tensor(
    site: ActivationSite,
    inputs: tuple[object, ...],
    output: object,
) -> Tensor:
    if site.capture == "input":
        return cast(Tensor, inputs[0])
    return activation_tensor(output)


class PersistentActivationHooks:
    """Attach each configured hook once and arm it for individual batches."""

    def __init__(self, model: PreTrainedModel, sites: Sequence[ActivationSite]) -> None:
        self._sites = tuple(sites)
        self._modules = {site.id: model.get_submodule(site.module) for site in sites}
        self._handles: list[RemovableHandle] = []
        self._token_indices: Tensor | None = None
        self._all_positions = False
        self._captured: dict[str, Tensor] = {}

    def __enter__(self) -> PersistentActivationHooks:
        for site in self._sites:
            handle = self._modules[site.id].register_forward_hook(self._hook(site))
            self._handles.append(handle)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.disarm()
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _hook(self, site: ActivationSite):
        def capture(_module: nn.Module, inputs: tuple[object, ...], output: object) -> None:
            if self._token_indices is None:
                return
            tensor = _captured_tensor(site, inputs, output)
            if self._all_positions:
                self._captured[site.id] = tensor.detach().cpu()
                return
            indices = self._token_indices.to(tensor.device)
            rows = torch.arange(len(indices), device=tensor.device)
            self._captured[site.id] = tensor[rows, indices].detach().cpu()

        return capture

    def arm(self, token_indices: Tensor, *, all_positions: bool = False) -> None:
        """Capture the indexed token per row, or the full [batch, seq, hidden] tensor."""

        self._captured = {}
        self._all_positions = all_positions
        self._token_indices = token_indices.detach().cpu()

    def take(self) -> dict[str, Tensor]:
        captured = self._captured
        self._captured = {}
        self._token_indices = None
        return captured

    def disarm(self) -> None:
        self._token_indices = None
        self._captured = {}


__all__ = ["PersistentActivationHooks", "activation_tensor"]
