"""Attribute-indexed prompt datasets."""

from __future__ import annotations

from collections.abc import Iterator

from pydantic import Field, PrivateAttr, model_validator

from multisteer.data.datasets.snapshot import DatasetSnapshot
from multisteer.data.datasets.training.base import (
    AffordanceRecord,
    AttributeDefinition,
    DatasetConfigError,
    FrozenModel,
)


def _validate_attribute_keys(attributes: dict[str, AttributeDefinition]) -> None:
    mismatched_ids = sorted(key for key, attribute in attributes.items() if key != attribute.id)
    if mismatched_ids:
        raise DatasetConfigError(
            f"attribute mapping keys must match their definitions: {mismatched_ids}"
        )


def _validate_compatible_attribute_set(
    attribute_ids: tuple[str, ...],
    incompatible_attribute_pairs: tuple[tuple[str, str], ...],
) -> None:
    selected = frozenset(attribute_ids)
    conflicts = sorted(
        {tuple(sorted(pair)) for pair in incompatible_attribute_pairs if selected.issuperset(pair)}
    )
    if conflicts:
        formatted = ", ".join(f"{left}/{right}" for left, right in conflicts)
        raise DatasetConfigError(f"selected attributes are incompatible: {formatted}")


def _match_prompt_ids_by_attribute(
    prompts_by_id: dict[str, AffordanceRecord],
    attributes: dict[str, AttributeDefinition],
) -> dict[str, frozenset[str]]:
    return {
        attribute_id: frozenset(
            prompt_id
            for prompt_id, record in prompts_by_id.items()
            if attribute.prompt_compatibility.accepts(record.affordances, domain=record.domain)
        )
        for attribute_id, attribute in sorted(attributes.items())
    }


def _select_relevant_prompts(
    prompts_by_id: dict[str, AffordanceRecord],
    prompt_ids_by_attribute: dict[str, frozenset[str]],
) -> dict[str, AffordanceRecord]:
    relevant_prompt_ids = frozenset().union(*prompt_ids_by_attribute.values())
    return {
        prompt_id: record
        for prompt_id, record in prompts_by_id.items()
        if prompt_id in relevant_prompt_ids
    }


class AttributeDataset(FrozenModel):
    """Validated prompts indexed by their compatible steering attributes."""

    snapshot: DatasetSnapshot
    attributes: dict[str, AttributeDefinition] = Field(min_length=1)
    incompatible_attribute_pairs: tuple[tuple[str, str], ...] = ()

    _prompts_by_id: dict[str, AffordanceRecord] = PrivateAttr()
    _prompt_ids_by_attribute: dict[str, frozenset[str]] = PrivateAttr()

    @model_validator(mode="before")
    @classmethod
    def attribute_ids_come_from_catalog_keys(cls, value: object) -> object:
        if isinstance(value, dict) and isinstance(value.get("attributes"), dict):
            return {
                **value,
                "attributes": {
                    key: {"id": key, **attribute} if isinstance(attribute, dict) else attribute
                    for key, attribute in value["attributes"].items()
                },
            }
        return value

    def model_post_init(self, _context: object) -> None:
        """Validate relationships between fields and build the lookup indexes."""

        _validate_attribute_keys(self.attributes)
        prompts_by_id = {
            record.prompt_id: record
            for record in sorted(self.snapshot.records, key=lambda record: record.prompt_id)
        }
        prompt_ids_by_attribute = _match_prompt_ids_by_attribute(prompts_by_id, self.attributes)
        self._prompts_by_id = _select_relevant_prompts(prompts_by_id, prompt_ids_by_attribute)
        self._prompt_ids_by_attribute = prompt_ids_by_attribute

    @property
    def prompts(self) -> tuple[AffordanceRecord, ...]:
        return tuple(self._prompts_by_id.values())

    @property
    def attribute_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.attributes))

    def compatible_prompts(self, attribute_ids: tuple[str, ...]) -> Iterator[AffordanceRecord]:
        """Yield prompts compatible with every requested attribute."""

        ids = tuple(sorted(attribute_ids))
        if not ids:
            raise DatasetConfigError("attribute selection is empty")
        if len(ids) != len(set(ids)):
            raise DatasetConfigError("attribute IDs must be unique")
        if unknown := sorted(set(ids) - self.attributes.keys()):
            raise DatasetConfigError(f"attributes are not loaded: {unknown}")
        _validate_compatible_attribute_set(ids, self.incompatible_attribute_pairs)

        common_prompt_ids = frozenset.intersection(
            *(self._prompt_ids_by_attribute[attribute_id] for attribute_id in ids)
        )
        return (self._prompts_by_id[prompt_id] for prompt_id in sorted(common_prompt_ids))


__all__ = ["AttributeDataset"]
