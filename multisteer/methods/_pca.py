"""Numerically stable PCA helpers shared by activation-steering methods."""

from typing import Literal

import torch
from torch import Tensor


def orient_direction(
    direction: Tensor,
    reference: Tensor,
    *,
    epsilon: float,
) -> Tensor:
    """Orient a unit PCA axis toward a semantic reference, with a deterministic fallback."""

    alignment = torch.dot(direction, reference)
    if alignment < -epsilon:
        return -direction
    if alignment > epsilon:
        return direction
    pivot = direction.abs().argmax()
    return torch.where(direction[pivot] < 0, -direction, direction)


def leading_principal_direction(
    samples: Tensor,
    reference: Tensor,
    *,
    epsilon: float,
    label: str,
    solver: Literal["svd", "dual"] = "svd",
) -> Tensor:
    """Return the oriented leading component of centered two-dimensional samples."""

    if solver not in ("svd", "dual"):
        raise ValueError(f"{label}: unknown PCA solver {solver!r}")
    if samples.ndim != 2 or reference.ndim != 1 or samples.shape[1] != reference.shape[0]:
        raise ValueError(f"{label}: PCA samples and reference have incompatible shapes")
    if len(samples) < 2:
        raise ValueError(f"{label}: PCA requires at least two samples")
    if not torch.isfinite(samples).all() or not torch.isfinite(reference).all():
        raise ValueError(f"{label}: PCA inputs must be finite")

    centered = samples.float() - samples.float().mean(dim=0, keepdim=True)
    if not torch.isfinite(centered).all():
        raise ValueError(f"{label}: centered PCA samples must be finite")
    if torch.linalg.vector_norm(centered) <= epsilon:
        raise ValueError(f"{label}: centered PCA samples are degenerate")
    if solver == "svd":
        _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
        if not torch.isfinite(singular_values).all() or singular_values[0] <= epsilon:
            raise ValueError(f"{label}: leading PCA component is degenerate")
        direction = vh[0]
    else:
        # For ICV, samples are extremely wide: one row per contrastive pair and
        # one column per hidden feature across every captured layer. The leading
        # eigenvector u of X X^T recovers the same leading right singular vector
        # as a full SVD through X^T u, without materializing the enormous Vh.
        gram = centered @ centered.mT
        eigenvalues, eigenvectors = torch.linalg.eigh(gram)
        leading_eigenvalue = eigenvalues[-1].clone()
        left_direction = eigenvectors[:, -1].clone()
        del gram, eigenvalues, eigenvectors
        if not torch.isfinite(leading_eigenvalue) or leading_eigenvalue <= epsilon**2:
            raise ValueError(f"{label}: leading PCA component is degenerate")
        direction = centered.mT @ left_direction
    norm = torch.linalg.vector_norm(direction)
    if not torch.isfinite(norm) or norm <= epsilon:
        raise ValueError(f"{label}: leading PCA direction is invalid")
    direction = direction / norm
    return orient_direction(direction, reference.float(), epsilon=epsilon).contiguous()


__all__ = ["leading_principal_direction", "orient_direction"]
