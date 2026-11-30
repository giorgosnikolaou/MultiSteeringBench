"""Extract Linear Artificial Tomography directions."""

from collections.abc import Mapping
from typing import Literal

import torch
from torch import Tensor

from multisteer.activations import ActivationDataset
from multisteer.methods._pca import leading_principal_direction
from multisteer.steering import SteeringExtractor


class LATExtractor(SteeringExtractor[dict[str, dict[str, Tensor]]]):
    """Fit PCA to reproducibly oriented activation differences."""

    def __init__(
        self,
        pooling: Literal["last", "mean"] = "last",
        pairing: Literal["contrastive", "positive_random"] = "contrastive",
        seed: int = 8,
        epsilon: float = 1e-8,
    ) -> None:
        if pooling not in ("last", "mean"):
            raise ValueError("LAT pooling must be 'last' or 'mean'")
        if pairing not in ("contrastive", "positive_random"):
            raise ValueError("LAT pairing must be 'contrastive' or 'positive_random'")
        if not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("LAT seed must be an integer in [0, 2**63)")
        if not torch.isfinite(torch.tensor(epsilon)) or epsilon <= 0:
            raise ValueError("LAT epsilon must be finite and positive")
        self.pooling: Literal["last", "mean"] = pooling
        self.pairing: Literal["contrastive", "positive_random"] = pairing
        self.seed = seed
        self.epsilon = float(epsilon)

    def _pool(self, activation: Tensor, lengths: Tensor) -> Tensor:
        if self.pooling == "last":
            rows = torch.arange(len(activation), device=activation.device)
            return activation[rows, lengths - 1].float()
        return activation.sum(dim=1, dtype=torch.float32) / lengths[:, None]

    def _direction(
        self,
        dataset: ActivationDataset,
        site_id: str,
        *,
        device: str | torch.device,
    ) -> Tensor:
        positives = []
        negatives = []
        for batch in dataset.iter_site_batches(site_id, device=device):
            positives.append(self._pool(batch.positive, batch.positive_lengths))
            negatives.append(self._pool(batch.negative, batch.negative_lengths))
        positive = torch.cat(positives).float()
        negative = torch.cat(negatives).float()
        label = f"{dataset.manifest.attribute_id}/{site_id}"
        if len(positive) < 4:
            raise ValueError(f"{label}: LAT requires at least four positive activations")

        # RepE randomizes the order within each contrastive pair before PCA. Our bank
        # records positive and negative branches in a fixed order, so assign an equal,
        # seeded mixture of signs. Without this step, centering PCA would remove the
        # shared positive-minus-negative signal that LAT is intended to recover.
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed)
        if self.pairing == "contrastive":
            differences = positive - negative
            permutation = torch.randperm(len(differences), generator=generator)
            signs = torch.ones(len(differences), dtype=torch.float32)
            signs[permutation[len(differences) // 2 :]] = -1
            differences = differences * signs.to(differences.device)[:, None]
        else:
            # AxBench's LAT baseline instead shuffles positive activations and
            # subtracts the two random halves, then normalizes every difference.
            # Keep it as an explicit ablation.
            permutation = torch.randperm(len(positive), generator=generator).to(positive.device)
            pair_count = len(positive) // 2
            differences = positive.index_select(
                0, permutation[:pair_count]
            ) - positive.index_select(0, permutation[pair_count : 2 * pair_count])
        norms = torch.linalg.vector_norm(differences, dim=1)
        differences = differences[norms > self.epsilon]
        norms = norms[norms > self.epsilon]
        if len(differences) < 2:
            raise ValueError(f"{label}: LAT has fewer than two nonzero pair differences")
        if self.pairing == "positive_random":
            differences = differences / norms[:, None]

        # PCA axes have arbitrary sign. Orient the axis so a positive request points
        # toward the positive branch rather than relying on an implementation-specific SVD sign.
        reference = positive.mean(dim=0) - negative.mean(dim=0)
        return leading_principal_direction(
            differences,
            reference,
            epsilon=self.epsilon,
            label=label,
        )

    def extract(
        self,
        activations: Mapping[str, ActivationDataset],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, dict[str, Tensor]]:
        if not activations:
            raise ValueError("LAT requires at least one activation dataset")
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise ValueError("LAT fitted state requires a floating-point dtype")
        return {
            attribute: {
                site.id: self._direction(dataset, site.id, device=device).float()
                for site in sorted(dataset.manifest.sites, key=lambda value: value.id)
            }
            for attribute, dataset in sorted(activations.items())
        }


__all__ = ["LATExtractor"]
