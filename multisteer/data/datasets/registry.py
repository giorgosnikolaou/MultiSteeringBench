"""Dataset factories returning the same validated, fingerprinted snapshot contract."""

from typing import Any

from pydantic import Field, model_validator

from multisteer.core import FrozenModel, Identifier
from multisteer.data.datasets.loaders import load_huggingface, load_local
from multisteer.data.datasets.snapshot import DatasetSnapshot
from multisteer.registry import Registry

DATASETS: Registry[DatasetSnapshot] = Registry("dataset")


def register_dataset(implementation) -> None:
    DATASETS.register(implementation)


register_dataset(load_huggingface)
register_dataset(load_local)


class DataConfig(FrozenModel):
    handler: Identifier
    args: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_handler(self):
        DATASETS.validate(self.handler, self.args)
        return self


def load_data(config: DataConfig | dict) -> DatasetSnapshot:
    config = DataConfig.model_validate(config)
    snapshot = DATASETS.create(config.handler, config.args)
    if not isinstance(snapshot, DatasetSnapshot):
        raise TypeError("dataset handlers must return a validated DatasetSnapshot")
    return snapshot
