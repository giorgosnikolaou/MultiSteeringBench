"""Extract unit CAA directions for spillover-aware composition."""

from collections.abc import Mapping
from typing import Literal

import torch
from torch import Tensor

from multisteer.activations import ActivationDataset
from multisteer.methods.caa import CAAExtractor
from multisteer.steering import SteeringExtractor


class SpilloverAwareCAAExtractor(SteeringExtractor[dict[str, dict[str, Tensor]]]):
    """Compute CAA means in float32 and unit-normalize every site direction."""

    def __init__(self, pooling: Literal["last", "mean"] = "last") -> None:
        self._caa = CAAExtractor(pooling=pooling)

    @property
    def pooling(self) -> Literal["last", "mean"]:
        return self._caa.pooling

    def extract(
        self,
        activations: Mapping[str, ActivationDataset],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, dict[str, Tensor]]:
        if not activations:
            raise ValueError("spillover-aware CAA requires at least one attribute")
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise ValueError("spillover-aware CAA fitted state requires a floating-point dtype")

        raw = self._caa.extract(activations, device=device, dtype=torch.float32)
        directions: dict[str, dict[str, Tensor]] = {}
        for attribute, vectors in raw.items():
            directions[attribute] = {}
            for site_id, vector in vectors.items():
                norm = torch.linalg.vector_norm(vector)
                if not torch.isfinite(norm) or norm.item() == 0:
                    raise ValueError(
                        f"{attribute}/{site_id}: cannot normalize a zero or non-finite CAA vector"
                    )
                directions[attribute][site_id] = (vector / norm).float()
        return directions
