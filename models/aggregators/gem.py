"""Generalized-mean (GeM) pooling."""

import torch

from models.aggregators.base import Aggregator


class GeM(Aggregator):
    """Generalized mean of each channel, with one exponent shared by all channels.

    ``f = mean(x^p)^(1/p)`` over the spatial positions (Radenovic et al.,
    "Fine-tuning CNN Image Retrieval with No Human Annotation", TPAMI 2019,
    Eq. 3): ``p = 1`` is average pooling, ``p -> inf`` is max pooling.

    ``p`` starts from ``p_init`` and is trained unless ``learn_p`` is false.
    Activations are clamped to ``eps``, because the gradient with respect to
    ``p`` contains ``log(x)``.
    """

    def __init__(self, in_channels, p_init=3.0, learn_p=True, eps=1e-6):
        super().__init__(in_channels)
        self.p = torch.nn.Parameter(torch.tensor(float(p_init)), requires_grad=learn_p)
        self.eps = eps

    @property
    def output_dim(self):
        return self.in_channels

    def forward(self, features):
        # In float16 x^p overflows for moderate activations and eps^p is zero.
        with torch.autocast(device_type=features.device.type, enabled=False):
            powers = features.float().clamp(min=self.eps).pow(self.p)
            return powers.mean(dim=(2, 3)).pow(1.0 / self.p)

    def epoch_stats(self):
        return {"p": self.p.item()}
