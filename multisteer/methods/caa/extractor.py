"""Learn CAA parameters from independently captured attribute activations."""

from collections.abc import Mapping
from typing import Literal

import torch
from torch import Tensor

from multisteer.activations import ActivationDataset
from multisteer.steering import SteeringExtractor


def _normalize_mean_norm(
    vectors: Mapping[str, Mapping[str, Tensor]], *, dtype: torch.dtype
) -> dict[str, dict[str, Tensor]]:
    """Match every behavior vector to the per-site mean norm used by CAA."""

    norms: dict[str, dict[str, Tensor]] = {}
    by_site: dict[str, list[Tensor]] = {}
    for attribute, site_vectors in vectors.items():
        norms[attribute] = {}
        for site_id, vector in site_vectors.items():
            norm = torch.linalg.vector_norm(vector.float())
            if not torch.isfinite(norm) or norm.item() == 0:
                raise ValueError(
                    f"{attribute}/{site_id}: cannot normalize a zero or non-finite CAA vector"
                )
            norms[attribute][site_id] = norm
            by_site.setdefault(site_id, []).append(norm)

    mean_norms = {site_id: torch.stack(values).mean() for site_id, values in by_site.items()}
    return {
        attribute: {
            site_id: (vector.float() * (mean_norms[site_id] / norms[attribute][site_id])).to(
                dtype=dtype
            )
            for site_id, vector in site_vectors.items()
        }
        for attribute, site_vectors in vectors.items()
    }


class CAAExtractor(SteeringExtractor[dict[str, dict[str, Tensor]]]):
    def __init__(self, pooling: Literal["last", "mean"] = "last") -> None:
        if pooling not in ("last", "mean"):
            raise ValueError("CAA pooling must be 'last' or 'mean'")
        self.pooling: Literal["last", "mean"] = pooling

    def _pool(self, activation: Tensor, lengths: Tensor) -> Tensor:
        if self.pooling == "last":
            rows = torch.arange(len(activation), device=activation.device)
            return activation[rows, lengths - 1].float()
        return activation.sum(dim=1, dtype=torch.float32) / lengths[:, None]

    def _mean_differences(
        self, dataset: ActivationDataset, device: str | torch.device
    ) -> dict[str, Tensor]:
        vectors: dict[str, Tensor] = {}
        for site in dataset.manifest.sites:
            sums = []
            for batch in dataset.iter_site_batches(site.id, device=device):
                positive = self._pool(batch.positive, batch.positive_lengths)
                negative = self._pool(batch.negative, batch.negative_lengths)
                sums.append((positive - negative).sum(dim=0))
            mean = torch.stack(sums).sum(dim=0) / len(dataset)
            vectors[site.id] = mean
        return vectors

    def extract(
        self,
        activations: Mapping[str, ActivationDataset],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, dict[str, Tensor]]:
        """Return per-site mean-norm-normalized vectors without retaining fitted state."""
        raw = {
            attribute: self._mean_differences(dataset, device)
            for attribute, dataset in activations.items()
        }
        return _normalize_mean_norm(raw, dtype=dtype)
