"""Steering methods selected by stable handler names."""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import Field, model_validator

from multisteer.core import FrozenModel, Identifier
from multisteer.methods.caa import CAA
from multisteer.methods.icv import ICV
from multisteer.methods.k_steering import KSteering
from multisteer.methods.lat import LAT
from multisteer.methods.orbit import ORBIT
from multisteer.methods.spillover_caa import SpilloverAwareCAA
from multisteer.registry import Registry
from multisteer.steering import SteeringMethod

METHODS: Registry[SteeringMethod] = Registry("method")


def register_method(implementation) -> None:
    METHODS.register(implementation)


register_method(CAA)
register_method(ICV)
register_method(KSteering)
register_method(LAT)
register_method(ORBIT)
register_method(SpilloverAwareCAA)


class CalibrationStage(FrozenModel):
    """Search templates whose targets belong to one calibration lifecycle stage."""

    shared: dict[Identifier, dict[str, Any]] = Field(default_factory=dict)
    per_attribute: dict[Identifier, dict[str, Any]] = Field(default_factory=dict)
    overrides: dict[Identifier, dict[str, Any]] = Field(default_factory=dict)


class MethodCalibration(FrozenModel):
    """Fit- and request-stage search templates interpreted by calibration."""

    fit: CalibrationStage = Field(default_factory=CalibrationStage)
    request: CalibrationStage = Field(default_factory=CalibrationStage)
    enqueue_defaults: bool = False
    # Also enqueue the default point at nine more layers spread over the layer choices.
    # Methods without a layer parameter (all-layer methods such as ICV) turn this off.
    layer_sweep: bool = True
    initial_trials: tuple[dict[Identifier, Any], ...] = ()


class MethodConfig(FrozenModel):
    handler: Identifier
    args: dict[str, Any] = Field(default_factory=dict)
    request: dict[str, Any] = Field(default_factory=dict)
    # Runtime exports contain only executable method settings and omit calibration metadata.
    calibration: MethodCalibration | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def valid_handler(self):
        METHODS.validate(self.handler, self.args)
        return self


def bind_method_active_attributes(
    config: MethodConfig | Mapping[str, Any],
    attributes: Sequence[Identifier],
) -> MethodConfig:
    """Let a method map the active benchmark selection into its request schema."""

    resolved = MethodConfig.model_validate(config)
    implementation = METHODS.definition(resolved.handler).implementation
    request = implementation.bind_active_attributes(resolved.request, tuple(attributes))
    return resolved.model_copy(update={"request": request})


def create_method(config: MethodConfig | dict) -> SteeringMethod:
    config = MethodConfig.model_validate(config)
    method = METHODS.create(config.handler, config.args)
    if not isinstance(method, SteeringMethod):
        raise TypeError("method handlers must return a SteeringMethod")
    if config.request:
        method.parse_request(config.request)
    return method
