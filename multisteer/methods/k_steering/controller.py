"""K-Steering request and context-dependent activation-gradient controller."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import Field, FiniteFloat
from torch import Tensor

from multisteer.activations import ActivationSite
from multisteer.core import Identifier
from multisteer.methods.k_steering.trainer import KSteeringSiteState, classifier_from_state
from multisteer.steering import SteeringController, SteeringRequest
from multisteer.steering.operation import SteeringOperation


class KSteeringRequest(SteeringRequest):
    """Choose labels to raise or lower with the fitted nonlinear classifier."""

    target_attributes: tuple[Identifier, ...] = ()
    avoid_attributes: tuple[Identifier, ...] = ()
    strength: FiniteFloat = 1.0
    steps: int = Field(default=1, gt=0, strict=True)
    step_size_decay: FiniteFloat = 1.0

    @property
    def targeted_attributes(self) -> tuple[Identifier, ...]:
        return self.target_attributes


class KSteeringOperation(SteeringOperation):
    """Paper Algorithm 1 with the classifier gradient written out explicitly.

    The loss for one sequence is the mean over its steered tokens of the mean avoid
    logits minus the mean target logits. Its gradient with respect to each token is
    back-propagated by hand through the two-hidden-layer ReLU MLP, so the edit needs
    no autograd and stays inside compiled graphs. Unused class rows are zero.
    """

    width_dims = {"input_weight": 1}

    def __init__(
        self,
        width: int,
        *,
        hidden_dim: int,
        max_classes: int,
        steps: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        del dtype
        self.width = width
        self.steps = steps
        f32 = {"dtype": torch.float32, "device": device}
        self.register_buffer("input_weight", torch.zeros(hidden_dim, width, **f32), False)
        self.register_buffer("input_bias", torch.zeros(hidden_dim, **f32), False)
        self.register_buffer("hidden_weight", torch.zeros(hidden_dim, hidden_dim, **f32), False)
        self.register_buffer("hidden_bias", torch.zeros(hidden_dim, **f32), False)
        self.register_buffer("output_weight", torch.zeros(max_classes, hidden_dim, **f32), False)
        # Per class: how often it appears among the targets and the avoided labels.
        self.register_buffer("target_classes", torch.zeros(max_classes, **f32), False)
        self.register_buffer("avoid_classes", torch.zeros(max_classes, **f32), False)
        self.register_buffer("target_size", torch.zeros((), **f32), False)
        self.register_buffer("avoid_size", torch.zeros((), **f32), False)
        self.register_buffer("step_sizes", torch.zeros(steps, **f32), False)

    def forward(self, activation: Tensor, mask: Tensor, counts: Tensor) -> Tensor:
        current = activation.float()
        steered = mask.to(dtype=torch.float32)[:, None]
        counts = counts.to(dtype=torch.float32)[:, None]
        # d loss / d logits, exactly as autograd forms it for the per-sequence means;
        # unsteered tokens get a zero gradient and pass through unchanged.
        target_scale = steered / (counts * self.target_size).clamp_min(1)
        avoid_scale = steered / (counts * self.avoid_size).clamp_min(1)
        logit_gradient = avoid_scale * self.avoid_classes - target_scale * self.target_classes
        for step in range(self.steps):
            first = F.linear(current, self.input_weight, self.input_bias)
            second = F.linear(torch.relu(first), self.hidden_weight, self.hidden_bias)
            gradient = (logit_gradient @ self.output_weight) * (second > 0)
            gradient = (gradient @ self.hidden_weight) * (first > 0)
            gradient = gradient @ self.input_weight
            current = current - self.step_sizes[step] * gradient
        return current.to(dtype=activation.dtype)


class KSteeringController(SteeringController):
    operation = KSteeringOperation

    def __init__(
        self,
        state: KSteeringSiteState,
        site: ActivationSite,
        request: KSteeringRequest,
    ) -> None:
        self._sites = (site,)
        # Retained for diagnostics: the frozen classifier whose logits the edit moves.
        with torch.inference_mode(False):
            self._classifier = classifier_from_state(state)
        indices = {attribute: index for index, attribute in enumerate(state.attributes)}
        classes = len(state.attributes)
        targets = torch.zeros(classes)
        avoids = torch.zeros(classes)
        for attribute in request.target_attributes:
            targets[indices[attribute]] += 1
        for attribute in request.avoid_attributes:
            avoids[indices[attribute]] += 1
        self._state = {
            site.id: {
                "input_weight": state.input_weight.float(),
                "input_bias": state.input_bias.float(),
                "hidden_weight": state.hidden_weight.float(),
                "hidden_bias": state.hidden_bias.float(),
                "output_weight": state.output_weight.float(),
                "target_classes": targets,
                "avoid_classes": avoids,
                "target_size": float(len(request.target_attributes)),
                "avoid_size": float(len(request.avoid_attributes)),
                "step_sizes": torch.tensor(
                    [
                        float(request.strength) * float(request.step_size_decay) ** step
                        for step in range(request.steps)
                    ],
                    dtype=torch.float32,
                ),
            }
        }
        self._options = {
            "hidden_dim": state.input_weight.shape[0],
            "max_classes": classes,
            "steps": request.steps,
        }

    @property
    def sites(self) -> Sequence[ActivationSite]:
        return self._sites

    def states(self) -> dict[str, dict[str, Any]]:
        return self._state

    def operation_options(self, site_id: str) -> dict[str, Any]:
        del site_id
        return dict(self._options)


__all__ = ["KSteeringController", "KSteeringOperation", "KSteeringRequest"]
