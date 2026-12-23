"""Retrieval model: truncated ResNet backbone followed by an aggregation layer."""

import torch
import torch.nn.functional as F

from models.aggregators import build_aggregator
from models.backbone import ResNetBackbone


class VPRModel(torch.nn.Module):
    """Return one L2-normalized float32 descriptor per image.

    ``config`` holds everything needed to rebuild the architecture with
    ``VPRModel(**config)``, including the default aggregator hyperparameters.
    """

    def __init__(
        self,
        backbone="resnet18",
        crop_layer="conv4",
        train_from="all",
        aggregation="gap",
        agg_config=None,
        pretrained=False,
    ):
        super().__init__()
        self.backbone = ResNetBackbone(backbone, crop_layer, train_from, pretrained)
        self.aggregator, agg_config = build_aggregator(
            aggregation, self.backbone.output_channels, agg_config
        )
        self.config = {
            "backbone": backbone,
            "crop_layer": crop_layer,
            "train_from": train_from,
            "aggregation": aggregation,
            "agg_config": agg_config,
        }

    @property
    def output_dim(self):
        return self.aggregator.output_dim

    def forward(self, images):
        descriptors = self.aggregator(self.backbone(images))
        # Under autocast the features are float16: the norm and the similarities
        # computed from the descriptors need float32.
        return F.normalize(descriptors.float(), p=2, dim=1)
