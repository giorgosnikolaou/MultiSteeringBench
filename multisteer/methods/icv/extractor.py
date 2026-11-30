"""Extract paired, all-site In-Context Vectors from activation banks."""

from collections.abc import Mapping
from typing import Literal

import torch
from torch import Tensor

from multisteer.activations import ActivationDataset
from multisteer.methods._pca import leading_principal_direction
from multisteer.steering import SteeringExtractor


class ICVExtractor(SteeringExtractor[dict[str, dict[str, Tensor]]]):
    """Fit one joint PCA direction to concatenated positive-negative site differences."""

    def __init__(
        self,
        pooling: Literal["last", "mean"] = "last",
        solver: Literal["dual", "svd"] = "dual",
        epsilon: float = 1e-8,
    ) -> None:
        if pooling not in ("last", "mean"):
            raise ValueError("ICV pooling must be 'last' or 'mean'")
        if solver not in ("dual", "svd"):
            raise ValueError("ICV solver must be 'dual' or 'svd'")
        if not torch.isfinite(torch.tensor(epsilon)) or epsilon <= 0:
            raise ValueError("ICV epsilon must be finite and positive")
        self.pooling: Literal["last", "mean"] = pooling
        self.solver: Literal["dual", "svd"] = solver
        self.epsilon = float(epsilon)

    def _pool(self, activation: Tensor, lengths: Tensor) -> Tensor:
        if self.pooling == "last":
            rows = torch.arange(len(activation), device=activation.device)
            return activation[rows, lengths - 1].float()
        return activation.sum(dim=1, dtype=torch.float32) / lengths[:, None]

    def _attribute_vectors(
        self,
        dataset: ActivationDataset,
        *,
        device: str | torch.device,
    ) -> dict[str, Tensor]:
        sites = tuple(sorted(dataset.manifest.sites, key=lambda value: value.id))
        widths = [dataset.activation_width(site.id) for site in sites]
        row_count = len(dataset)
        differences = torch.empty(
            (row_count, sum(widths)), device=device, dtype=torch.float32
        )
        column_offset = 0
        for site, width in zip(sites, widths, strict=True):
            row_offset = 0
            for batch in dataset.iter_site_batches(site.id, device=device):
                positive = self._pool(batch.positive, batch.positive_lengths)
                negative = self._pool(batch.negative, batch.negative_lengths)
                if positive.shape != negative.shape or positive.shape[1] != width:
                    raise ValueError(
                        f"{dataset.manifest.attribute_id}/{site.id}: "
                        "ICV activation batches have incompatible shapes"
                    )
                next_row = row_offset + len(positive)
                if next_row > row_count:
                    raise ValueError(
                        f"{dataset.manifest.attribute_id}: ICV site has too many rows"
                    )
                positive.sub_(negative)
                differences[
                    row_offset:next_row, column_offset : column_offset + width
                ].copy_(positive)
                row_offset = next_row
            if row_offset != row_count:
                raise ValueError(
                    f"{dataset.manifest.attribute_id}: ICV sites have inconsistent row counts"
                )
            column_offset += width

        # ICV treats all layers as one representation before PCA. Splitting the
        # resulting global unit vector recovers the component injected at each site.
        label = f"{dataset.manifest.attribute_id}/joint-sites"
        direction = leading_principal_direction(
            differences,
            differences.mean(dim=0),
            epsilon=self.epsilon,
            label=label,
            solver=self.solver,
        )
        return {
            site.id: component.float().contiguous()
            for site, component in zip(sites, direction.split(widths), strict=True)
        }

    def extract(
        self,
        activations: Mapping[str, ActivationDataset],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, dict[str, Tensor]]:
        if not activations:
            raise ValueError("ICV requires at least one activation dataset")
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise ValueError("ICV fitted state requires a floating-point dtype")
        return {
            attribute: self._attribute_vectors(dataset, device=device)
            for attribute, dataset in sorted(activations.items())
        }


__all__ = ["ICVExtractor"]
