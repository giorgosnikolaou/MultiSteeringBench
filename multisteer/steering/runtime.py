"""Hook lifecycle and token selection shared by every steering method."""

import inspect
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal
from weakref import WeakSet

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle
from transformers import PreTrainedModel

from multisteer.activations.models import ActivationSite
from multisteer.steering.base import SteeringController
from multisteer.steering.models import SteeringContext

# Also reject nesting through two wrappers around the same underlying model.
_ACTIVE_MODELS: WeakSet[nn.Module] = WeakSet()


def _token_mask(values: Mapping[str, Any], scope: Literal["last", "all"]) -> Tensor:
    """Select current tokens from an ordinary full-prefix attention mask."""
    inputs = values.get("input_ids")
    if inputs is None:
        inputs = values["inputs_embeds"]
    batch, length = inputs.shape[:2]
    mask = values.get("attention_mask")
    if mask is None:
        valid = torch.ones((batch, length), dtype=torch.bool, device=inputs.device)
    else:
        if mask.ndim != 2:
            raise ValueError("steering expects a two-dimensional token attention_mask")
        valid = mask[:, -length:].to(device=inputs.device, dtype=torch.bool)
    if scope == "last":
        indices = torch.arange(length, device=valid.device).expand(batch, length)
        last = indices.masked_fill(~valid, -1).amax(dim=1)
        return valid & (indices == last[:, None])
    return valid


class _Hooks:
    def __init__(
        self, model: PreTrainedModel, controller: SteeringController, scope: Literal["last", "all"]
    ) -> None:
        self.controller = controller
        self.scope: Literal["last", "all"] = scope
        self.signature = inspect.signature(model.forward)
        self.token_mask: Tensor  # Set by the model's pre-hook before any site hook runs.

    def begin(self, _module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        values = kwargs
        if args:
            values = {**kwargs, **self.signature.bind_partial(*args, **kwargs).arguments}
        self.token_mask = _token_mask(values, self.scope)

    def edit(self, activation: Tensor, site: ActivationSite) -> Tensor:
        context = SteeringContext(site=site, token_mask=self.token_mask.to(activation.device))
        edited = self.controller.transform(activation, context)
        return torch.where(context.token_mask.unsqueeze(-1), edited, activation)

    def output_hook(self, site: ActivationSite):
        def apply(_module: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, Tensor):
                return self.edit(output, site)
            if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
                return (self.edit(output[0], site), *output[1:])
            raise TypeError(f"{site.id}: expected a tensor or tuple with a leading tensor")

        return apply

    def input_hook(self, site: ActivationSite, input_name: str):
        def apply(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
            activation = args[0] if args else kwargs.get(input_name)
            if not isinstance(activation, Tensor):
                raise TypeError(f"{site.id}: expected a leading tensor input")
            edited = self.edit(activation, site)
            if args:
                return (edited, *args[1:]), kwargs
            return args, {**kwargs, input_name: edited}

        return apply


@contextmanager
def steering_hooks(
    model: PreTrainedModel,
    controller: SteeringController,
    token_scope: Literal["last", "all"],
) -> Iterator[None]:
    """Activate one controller on a model, removing every hook even after failure."""
    if model in _ACTIVE_MODELS:
        raise RuntimeError("nested steering contexts on the same model are not supported")
    sites = tuple(controller.sites)
    if len({(site.module, site.capture) for site in sites}) != len(sites):
        raise ValueError("a controller must combine edits for the same module and capture side")
    modules = [(site, model.get_submodule(site.module)) for site in sites]
    hooks = _Hooks(model, controller, token_scope)
    handles: list[RemovableHandle] = []
    _ACTIVE_MODELS.add(model)
    try:
        if modules:
            handles.append(model.register_forward_pre_hook(hooks.begin, with_kwargs=True))
        for site, module in modules:
            if site.capture == "input":
                input_name = next(iter(inspect.signature(module.forward).parameters))
                handle = module.register_forward_pre_hook(
                    hooks.input_hook(site, input_name), with_kwargs=True
                )
            else:
                handle = module.register_forward_hook(hooks.output_hook(site))
            handles.append(handle)
        yield
    finally:
        for handle in handles:
            handle.remove()
        _ACTIVE_MODELS.discard(model)
