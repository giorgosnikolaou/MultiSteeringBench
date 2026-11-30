"""Transformers model loading and scoped steering for use from Python.

Every pipeline stage runs the model through the vLLM worker in ``multisteer.model``. The test
suite's vLLM fakes and the method tests use this path to apply the same steering operations to
small Transformers models without vLLM.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Self, cast

import torch
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    GenerationConfig,
    PretrainedConfig,
    PreTrainedModel,
)

from multisteer.steering import SteeringMethod, SteeringRequest
from multisteer.steering.runtime import steering_hooks


class SteerableModel[RequestT: SteeringRequest](nn.Module):
    base_model: PreTrainedModel

    def __init__(self, base_model: PreTrainedModel, method: SteeringMethod[RequestT]) -> None:
        super().__init__()
        self.base_model = base_model
        self.method = method
        self.training = base_model.training
        self._steering_active = False

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model(*args, **kwargs)

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        if self._steering_active:
            # Last-token steering relies on earlier steered states remaining in the KV cache.
            kwargs["use_cache"] = True
        return self.base_model.generate(*args, **kwargs)  # type: ignore

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("base_model"), name)

    @property
    def config(self) -> PretrainedConfig:
        return self.base_model.config

    @property
    def generation_config(self) -> GenerationConfig:
        return cast(GenerationConfig, self.base_model.generation_config)

    @generation_config.setter
    def generation_config(self, value: GenerationConfig) -> None:
        self.base_model.generation_config = value

    @property
    def device(self) -> torch.device:
        return self.base_model.device

    @property
    def dtype(self) -> torch.dtype:
        return self.base_model.dtype

    @contextmanager
    def steer(self, request: RequestT) -> Iterator[Self]:
        if not isinstance(request, self.method.request_type):
            raise TypeError(
                f"{type(self.method).__name__} requires {self.method.request_type.__name__}"
            )
        controller = self.method.build_controller(request)
        with steering_hooks(self.base_model, controller, request.token_scope):
            self._steering_active = True
            try:
                yield self
            finally:
                self._steering_active = False


def load_model(model_args: Mapping[str, Any]) -> PreTrainedModel:
    """Load a Transformers causal LM."""

    return cast(PreTrainedModel, AutoModelForCausalLM.from_pretrained(**dict(model_args)))


__all__ = ["SteerableModel", "load_model"]
