"""Interface shared by all aggregation layers."""

import torch


class Aggregator(torch.nn.Module):
    """Map a feature map ``[B, C, H, W]`` to descriptors ``[B, output_dim]``.

    Subclasses take ``in_channels`` and their own hyperparameters as keyword
    arguments, all with default values, and implement ``output_dim`` and
    ``forward``. Descriptors are returned without the final L2 normalization,
    which is applied by the model.

    Default values are read from the constructor signature and saved in the
    checkpoint. A subclass that takes ``**hparams`` (needed when a name is a
    Python keyword) sets ``self.hparams`` to the complete dictionary instead.

    A subclass may also define ``init_from_features(features)``. Training calls
    it once, before the first epoch of a new run, with local features of
    training images: a float32 CPU tensor ``[N, C]``, not normalized.

    ``epoch_stats`` may be overridden to log values of the layer.
    """

    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    @property
    def output_dim(self):
        raise NotImplementedError(f"{type(self).__name__} must define output_dim")

    def forward(self, features):
        raise NotImplementedError(f"{type(self).__name__} must define forward")

    def epoch_stats(self):
        """Return numbers to log for the epoch, e.g. ``{"p": self.p.item()}``.

        Training calls it once per epoch, after the last training step and
        before the validation. A layer that accumulates values in ``forward``
        should do it only when ``self.training`` is true and reset them here.
        """
        return {}
