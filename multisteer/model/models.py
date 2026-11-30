"""Registry target for vLLM's ``model_class_overrides``: the plan's steered class."""

from __future__ import annotations

import os

from multisteer.model.plan import PLAN_ENV, RuntimePlan
from multisteer.model.runtime import create_steered_model, import_object


def _configured_model_class():
    try:
        plan = RuntimePlan.read(os.environ[PLAN_ENV])
    except KeyError as error:
        raise RuntimeError(f"{PLAN_ENV} must be set before vLLM imports this module") from error
    return create_steered_model(import_object(plan.base_class), plan)


SteeredForCausalLM = _configured_model_class()

__all__ = ["PLAN_ENV", "SteeredForCausalLM"]
