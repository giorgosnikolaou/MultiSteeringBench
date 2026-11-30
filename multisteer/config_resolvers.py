"""Small deterministic OmegaConf resolvers used by steering profiles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def activation_sites(templates: Sequence[Mapping]) -> list[dict]:
    """Expand compact inclusive layer ranges into concrete activation sites."""
    sites = []
    for template in templates:
        layers = template["layers"]
        low, high = layers["low"], layers["high"]
        if (
            not isinstance(low, int)
            or isinstance(low, bool)
            or not isinstance(high, int)
            or isinstance(high, bool)
            or low < 0
            or high < low
        ):
            raise ValueError("activation-site layers must be an inclusive nonnegative range")
        for layer in range(low, high + 1):
            try:
                site_id = str(template["id"]).format(layer=layer)
                module = str(template["module"]).format(layer=layer)
            except (KeyError, ValueError) as exc:
                raise ValueError("activation-site templates may only format {layer}") from exc
            sites.append(
                {
                    "id": site_id,
                    "module": module,
                    "layer": layer,
                    "component": template["component"],
                    "capture": template.get("capture", "output"),
                }
            )
    identifiers = [site["id"] for site in sites]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("expanded activation-site IDs must be unique")
    return sites


def site_ids(sites: Sequence[Mapping]) -> list[str]:
    """Return stable categorical labels for an expanded activation-site set."""
    return [str(site["id"]) for site in sites]


def singleton_site_values(sites: Sequence[Mapping]) -> dict[str, list[str]]:
    """Map each categorical site label to the request/fit singleton it represents."""
    return {str(site["id"]): [str(site["id"])] for site in sites}


__all__ = ["activation_sites", "singleton_site_values", "site_ids"]
