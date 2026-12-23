"""GeM pooling aggregation (placeholder)."""

from models.aggregators.base import Aggregator


class GeM(Aggregator):
    def __init__(self, in_channels, **hparams):
        raise NotImplementedError("The GeM pooling aggregation is not implemented yet.")
