"""Apply composed LAT directions as additive activation interventions."""

from multisteer.methods.caa.controller import CAAController, CAARequest


class LATRequest(CAARequest):
    """Select fitted LAT directions, sites, and signed steering scales."""


class LATController(CAAController):
    """LAT uses the same additive runtime operation as CAA."""


__all__ = ["LATController", "LATRequest"]
