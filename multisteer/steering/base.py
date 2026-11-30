"""Extractor, method, and controller extension points."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Self

import torch
from torch import Tensor

from multisteer.activations.models import ActivationSite
from multisteer.activations.storage import ActivationDataset
from multisteer.core import Identifier
from multisteer.steering.models import SteeringContext, SteeringRequest
from multisteer.steering.operation import SteeringOperation, apply_operation


class SteeringExtractor[StateT](ABC):
    @abstractmethod
    def extract(
        self,
        activations: Mapping[str, ActivationDataset],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> StateT:
        """Learn method-specific parameters from compatible activation-bank datasets."""
        ...


class SteeringController(ABC):
    """A request compiled into one operation state per edited site.

    ``states`` is the single description of the intervention: the vLLM runtime copies
    it into preallocated operation buffers, and ``transform`` applies the same
    operation class to Transformers activations.
    """

    operation: ClassVar[type[SteeringOperation]]

    @property
    @abstractmethod
    def sites(self) -> Sequence[ActivationSite]: ...

    @abstractmethod
    def states(self) -> dict[str, dict[str, Any]]:
        """Return each edited site's operation state (buffer name to value)."""
        ...

    def operation_options(self, site_id: str) -> dict[str, Any]:
        """Exact buffer capacities for ``site_id``; the vLLM runtime uses spare capacity."""
        del site_id
        return {}

    def site_operation(
        self, site_id: str, width: int, *, device: torch.device, dtype: torch.dtype
    ) -> SteeringOperation:
        """Build and cache the loaded operation for one site, device and dtype."""
        cache: dict[tuple[str, torch.device, torch.dtype], SteeringOperation] = (
            self.__dict__.setdefault("_operations", {})
        )
        key = (site_id, device, dtype)
        if key not in cache:
            operation = self.operation(
                width, dtype=dtype, device=device, **self.operation_options(site_id)
            )
            operation.load(self.states()[site_id])
            cache[key] = operation
        return cache[key]

    def transform(self, activation: Tensor, context: SteeringContext) -> Tensor:
        """Return an edited tensor of the same shape, dtype and device, without mutating input.

        The runtime applies token_mask to the result, preserving all other positions.
        """
        operation = self.site_operation(
            context.site.id,
            activation.shape[-1],
            device=activation.device,
            dtype=activation.dtype,
        )
        return apply_operation(operation, activation, context.token_mask.to(activation.device))


class SteeringMethod[RequestT: SteeringRequest](ABC):
    request_type: type[RequestT]
    # Opt in only when fit depends on args/activations/seed, not the runtime request.
    fit_reusable: bool = False
    # Store fitted tensors in the configured model dtype rather than float32.
    fit_model_dtype: bool = True

    @classmethod
    def bind_active_attributes(
        cls,
        request: Mapping[str, Any],
        attributes: Sequence[Identifier],
    ) -> dict[str, Any]:
        """Bind a benchmark selection when the request has method-specific target fields."""

        return dict(request)

    def parse_request(self, value: Mapping[str, Any]) -> RequestT:
        return self.request_type.model_validate(value)

    @abstractmethod
    def fit(
        self,
        activations: Mapping[str, ActivationDataset],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Self:
        """Fit compatible bank datasets; each method decides how to use token positions."""
        ...

    @abstractmethod
    def build_controller(self, request: RequestT) -> SteeringController: ...

    def runtime_operation(
        self, request: RequestT, *, max_attributes: int
    ) -> tuple[type[SteeringOperation], dict[str, Any]]:
        """The operation class and spare capacities a persistent runtime must allocate.

        ``request`` is the configured request template; ``max_attributes`` bounds how many
        attributes any later request may target.
        """
        del request, max_attributes
        raise NotImplementedError(f"{type(self).__name__} has no runtime operation")

    def runtime_state(self, request: RequestT) -> dict[str, dict[str, Any]]:
        """Compile one request into per-site operation states for a persistent runtime."""
        return self.build_controller(request).states()

    @abstractmethod
    def save(self, path: Path | str) -> None: ...

    @classmethod
    @abstractmethod
    def load(
        cls,
        path: Path | str,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Self: ...
