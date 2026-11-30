"""Extract ORBIT's per-attribute steering planes from paired activations."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from multisteer.activations import ActivationDataset
from multisteer.steering import SteeringExtractor


@dataclass(frozen=True)
class AttributePlane:
    """Orthonormal plane axes and the paper's projected contrastive boost."""

    axes: Tensor  # [rank, hidden], where rank is one or two
    boost: Tensor  # [hidden]


type ORBITState = dict[str, dict[str, AttributePlane]]


class ORBITExtractor(SteeringExtractor[ORBITState]):
    def __init__(
        self,
        pooling: Literal["last", "mean"] = "last",
        epsilon: float = 1e-8,
    ) -> None:
        if pooling not in ("last", "mean"):
            raise ValueError("ORBIT pooling must be 'last' or 'mean'")
        if not torch.isfinite(torch.tensor(epsilon)) or epsilon <= 0:
            raise ValueError("ORBIT epsilon must be finite and positive")
        self.pooling: Literal["last", "mean"] = pooling
        self.epsilon = float(epsilon)

    def _pool(self, activation: Tensor, lengths: Tensor) -> Tensor:
        if self.pooling == "last":
            rows = torch.arange(len(activation), device=activation.device)
            return activation[rows, lengths - 1].float()
        return activation.sum(dim=1, dtype=torch.float32) / lengths[:, None]

    @staticmethod
    def _canonicalize_sign(vector: Tensor) -> Tensor:
        """Remove PCA's arbitrary sign so repeated fits serialize identically."""
        pivot = vector.abs().argmax()
        return torch.where(vector[pivot] < 0, -vector, vector)

    def _plane(self, differences: Tensor, attribute: str, site_id: str) -> AttributePlane:
        mean = differences.mean(dim=0)
        mean_norm = torch.linalg.vector_norm(mean)
        if mean_norm <= self.epsilon:
            raise ValueError(f"{attribute}/{site_id}: mean contrastive direction is degenerate")

        first = mean / mean_norm
        axes = [first]
        centered = differences - mean
        if len(centered) > 1 and torch.linalg.vector_norm(centered) > self.epsilon:
            # PCA is fit to the paired differences, then made orthogonal to the mean axis.
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            residual = vh[0] - torch.dot(vh[0], first) * first
            residual_norm = torch.linalg.vector_norm(residual)
            if residual_norm > self.epsilon:
                axes.append(self._canonicalize_sign(residual / residual_norm))

        basis = torch.stack(axes)
        # Eq. 8: project the mean positive-negative gap onto the attribute plane.
        boost = (mean @ basis.T) @ basis
        return AttributePlane(axes=basis, boost=boost)

    def extract(
        self,
        activations: Mapping[str, ActivationDataset],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> ORBITState:
        """Return one deterministic rank-one or rank-two plane per attribute and site."""
        if not activations:
            raise ValueError("ORBIT requires at least one activation dataset")
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise ValueError("ORBIT fitted state requires a floating-point dtype")

        state: ORBITState = {}
        for attribute in sorted(activations):
            dataset = activations[attribute]
            state[attribute] = {}
            for site in sorted(dataset.manifest.sites, key=lambda value: value.id):
                batches = []
                for batch in dataset.iter_site_batches(site.id, device=device):
                    positive = self._pool(batch.positive, batch.positive_lengths)
                    negative = self._pool(batch.negative, batch.negative_lengths)
                    batches.append(positive - negative)
                differences = torch.cat(batches).float()
                plane = self._plane(differences, attribute, site.id)
                state[attribute][site.id] = AttributePlane(
                    axes=plane.axes.float(),
                    boost=plane.boost.float(),
                )
        return state


__all__ = ["AttributePlane", "ORBITExtractor", "ORBITState"]
