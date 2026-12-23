"""Global average pooling."""

from models.aggregators.base import Aggregator


class GAP(Aggregator):
    @property
    def output_dim(self):
        return self.in_channels

    def forward(self, features):
        return features.mean(dim=(2, 3))
