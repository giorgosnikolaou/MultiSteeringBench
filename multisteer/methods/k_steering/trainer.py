"""Train the paper's K-Steering classifier from saved positive prompt activations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import Tensor, nn

from multisteer.activations import ActivationDataset
from multisteer.hashing import canonical_json, sha256_text

NONE_ATTRIBUTE = "__none__"


class KSteeringClassifier(nn.Module):
    """Two-hidden-layer ReLU MLP reported by the K-Steering paper."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, activation: Tensor) -> Tensor:
        return self.layers(activation)


@dataclass(frozen=True)
class KSteeringSiteState:
    """Frozen classifier parameters and the exact shared prompt population used to fit them."""

    attributes: tuple[str, ...]
    common_prompt_count: int
    common_prompt_fingerprint: str
    input_weight: Tensor
    input_bias: Tensor
    hidden_weight: Tensor
    hidden_bias: Tensor
    output_weight: Tensor
    output_bias: Tensor


def classifier_from_state(state: KSteeringSiteState) -> KSteeringClassifier:
    """Build a frozen float32 classifier from persisted tensors."""

    classifier = KSteeringClassifier(
        state.input_weight.shape[1],
        state.input_weight.shape[0],
        state.output_weight.shape[0],
    )
    tensors = (
        state.input_weight,
        state.input_bias,
        state.hidden_weight,
        state.hidden_bias,
        state.output_weight,
        state.output_bias,
    )
    parameters = tuple(classifier.parameters())
    with torch.no_grad():
        for parameter, tensor in zip(parameters, tensors, strict=True):
            parameter.copy_(tensor.float())
            parameter.requires_grad_(False)
    classifier.eval()
    return classifier


def load_training_activations(
    datasets: Mapping[str, ActivationDataset],
    site_id: str,
    *,
    include_negative_class: bool = False,
) -> tuple[Tensor, Tensor, tuple[str, ...], tuple[str, ...]]:
    """Create a balanced prompt-by-class matrix from existing activation banks."""

    attributes = tuple(sorted(datasets))
    indices = {
        attribute: {source.prompt_id: index for index, source in enumerate(dataset.sources)}
        for attribute, dataset in datasets.items()
    }
    common_prompt_ids = tuple(
        sorted(set.intersection(*(set(values) for values in indices.values())))
    )
    if not common_prompt_ids:
        raise ValueError("K-Steering requires at least one common prompt_id")
    common_prompt_id_set = set(common_prompt_ids)

    positive_vectors: dict[str, dict[str, Tensor]] = {}
    negative_vectors: dict[str, dict[str, Tensor]] = {}
    for attribute in attributes:
        dataset = datasets[attribute]
        positive_vectors[attribute] = {
            source.prompt_id: activation.float().clone()
            for sources, activations in dataset.iter_positive_prompt_last_batches(site_id)
            for source, activation in zip(sources, activations, strict=True)
            if source.prompt_id in common_prompt_id_set
        }
        if include_negative_class:
            negative_vectors[attribute] = {
                source.prompt_id: activation.float().clone()
                for sources, activations in dataset.iter_negative_prompt_last_batches(site_id)
                for source, activation in zip(sources, activations, strict=True)
                if source.prompt_id in common_prompt_id_set
            }

    rows: list[Tensor] = []
    labels: list[int] = []
    for label, attribute in enumerate(attributes):
        for prompt_id in common_prompt_ids:
            rows.append(positive_vectors[attribute][prompt_id])
            labels.append(label)

    fitted_attributes = attributes
    if include_negative_class:
        # Give the pooled class the same number of rows as every positive class. Cycling the
        # source attribute keeps its negative instructions balanced without inventing averaged
        # activations that the model never produced.
        for index, prompt_id in enumerate(common_prompt_ids):
            source_attribute = attributes[index % len(attributes)]
            rows.append(negative_vectors[source_attribute][prompt_id])
            labels.append(len(attributes))
        fitted_attributes = (*attributes, NONE_ATTRIBUTE)

    return (
        torch.stack(rows),
        torch.tensor(labels, dtype=torch.long),
        fitted_attributes,
        common_prompt_ids,
    )


def _site_seed(seed: int, site_id: str) -> int:
    digest = sha256(f"{seed}\0{site_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63)


def train_classifier(
    activation: Tensor,
    labels: Tensor,
    attributes: tuple[str, ...],
    common_prompt_ids: tuple[str, ...],
    *,
    site_id: str,
    hidden_dim: int,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str | torch.device,
) -> KSteeringSiteState:
    """Fit the paper MLP with cross-entropy and deterministic local randomness."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(_site_seed(seed, site_id))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_site_seed(seed, site_id))
        classifier = KSteeringClassifier(activation.shape[-1], hidden_dim, len(attributes))
    classifier = classifier.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=learning_rate)

    for _ in range(epochs):
        order = torch.randperm(len(activation), generator=generator)
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch = activation[rows].to(device=device, dtype=torch.float32)
            targets = labels[rows].to(device=device)
            loss = nn.functional.cross_entropy(classifier(batch), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    parameters = tuple(
        parameter.detach().cpu().float().clone() for parameter in classifier.parameters()
    )
    if not all(torch.isfinite(parameter).all() for parameter in parameters):
        raise FloatingPointError(f"{site_id}: K-Steering training produced nonfinite parameters")

    return KSteeringSiteState(
        attributes=attributes,
        common_prompt_count=len(common_prompt_ids),
        common_prompt_fingerprint=sha256_text(canonical_json(common_prompt_ids)),
        input_weight=parameters[0],
        input_bias=parameters[1],
        hidden_weight=parameters[2],
        hidden_bias=parameters[3],
        output_weight=parameters[4],
        output_bias=parameters[5],
    )


__all__ = [
    "KSteeringClassifier",
    "KSteeringSiteState",
    "NONE_ATTRIBUTE",
    "classifier_from_state",
    "load_training_activations",
    "train_classifier",
]
