"""Truncated ResNet backbones with partial freezing."""

import torch
from torchvision import models

BACKBONES = ("resnet18", "resnet50")
# conv4 and conv5 are the names used in the ResNet paper; torchvision calls the
# same stages layer3 and layer4.
CROP_LAYERS = {"conv4": "layer3", "conv5": "layer4"}
TRAIN_FROM = ("none", "layer1", "layer2", "layer3", "layer4", "all")
_STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")


def _build_resnet(name, pretrained):
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        return models.resnet18(weights=weights)
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        return models.resnet50(weights=weights)
    raise ValueError(f"Unsupported backbone: {name}")


class ResNetBackbone(torch.nn.Module):
    """ResNet up to ``crop_layer``; stages before ``train_from`` are frozen.

    Only the stages up to the crop are kept, so parameter counts and
    checkpoints contain nothing unused. ``train_from="all"`` trains every kept
    stage, stem included; ``"none"`` freezes the whole backbone.
    """

    def __init__(self, name="resnet18", crop_layer="conv4", train_from="all", pretrained=False):
        super().__init__()
        if crop_layer not in CROP_LAYERS:
            raise ValueError(f"Unsupported crop layer: {crop_layer}")
        if train_from not in TRAIN_FROM:
            raise ValueError(f"Unsupported train-from value: {train_from}")
        stages = _STAGES[: _STAGES.index(CROP_LAYERS[crop_layer]) + 1]
        if train_from not in ("none", "all") and train_from not in stages:
            raise ValueError(
                f"--train-from {train_from} is beyond --crop-layer {crop_layer}: "
                f"the last stage of the model is {stages[-1]}."
            )

        resnet = _build_resnet(name, pretrained)
        self.stem = torch.nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        for stage in stages[1:]:
            setattr(self, stage, getattr(resnet, stage))
        self.stages = stages
        # Channels are read from the input of the layer that follows the crop.
        self.output_channels = (
            resnet.layer4[0].conv1.in_channels if crop_layer == "conv4" else resnet.fc.in_features
        )

        first_trained = {"none": len(stages), "all": 0}.get(train_from)
        if first_trained is None:
            first_trained = stages.index(train_from)
        for index, stage in enumerate(stages):
            getattr(self, stage).requires_grad_(index >= first_trained)

    def forward(self, images):
        features = images
        for stage in self.stages:
            features = getattr(self, stage)(features)
        return features

    def train(self, mode=True):
        """Set the training mode, keeping every BatchNorm in eval mode.

        A batch holds a few places with several similar images each, so its
        statistics are not representative of single images seen at retrieval
        time. The ImageNet running statistics are therefore used both in
        training and in evaluation, and a descriptor never depends on the other
        images of its batch. The scale and bias of the BatchNorm layers are
        still trained in the stages that are not frozen.
        """
        super().train(mode)
        for module in self.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self
