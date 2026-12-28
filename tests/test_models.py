"""Backbone truncation and freezing, aggregator registry and descriptor contract."""

import pytest
import torch

import models.aggregators as aggregators
from models import AGGREGATORS, Aggregator, VPRModel

STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")


@pytest.mark.parametrize(("crop_layer", "channels"), [("conv4", 256), ("conv5", 512)])
def test_crop_keeps_only_the_used_layers(crop_layer, channels):
    model = VPRModel(crop_layer=crop_layer)
    descriptors = model(torch.randn(2, 3, 64, 64))
    assert descriptors.shape == (2, channels)
    assert model.output_dim == channels
    assert torch.allclose(descriptors.norm(dim=1), torch.ones(2))
    kept = {name.split(".")[1] for name in model.state_dict()}
    assert kept == set(STAGES[: 4 if crop_layer == "conv4" else 5])


def test_crop_matches_the_torchvision_feature_map():
    import torchvision

    resnet = torchvision.models.resnet18(weights=None).eval()
    model = VPRModel(crop_layer="conv5").eval()
    state = {}
    for name, value in resnet.state_dict().items():
        for source, target in (("conv1.", "stem.0."), ("bn1.", "stem.1.")):
            if name.startswith(source):
                name = target + name[len(source) :]
        if not name.startswith("fc."):
            state[name] = value
    model.backbone.load_state_dict(state)
    images = torch.randn(2, 3, 224, 224)
    resnet.fc = torch.nn.Identity()
    with torch.no_grad():
        expected = torch.nn.functional.normalize(resnet(images), dim=1)
        assert torch.allclose(model(images), expected, atol=1e-6)


@pytest.mark.parametrize(
    ("train_from", "trained"),
    [
        ("all", STAGES),
        ("layer1", STAGES[1:]),
        ("layer2", STAGES[2:]),
        ("layer3", STAGES[3:]),
        ("layer4", STAGES[4:]),
        ("none", ()),
    ],
)
def test_train_from_freezes_the_previous_stages(train_from, trained):
    backbone = VPRModel(crop_layer="conv5", train_from=train_from).backbone
    for stage in STAGES:
        flags = {p.requires_grad for p in getattr(backbone, stage).parameters()}
        assert flags == {stage in trained}, stage


def test_train_from_beyond_the_crop_is_an_error():
    with pytest.raises(ValueError, match="--train-from layer4 is beyond --crop-layer conv4"):
        VPRModel(crop_layer="conv4", train_from="layer4")


def test_batchnorm_statistics_do_not_change_in_training():
    model = VPRModel().train()
    assert model.training
    batchnorms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert batchnorms and not any(m.training for m in batchnorms)
    before = model.backbone.stem[1].running_mean.clone()
    model(torch.randn(4, 3, 64, 64))
    assert torch.equal(before, model.backbone.stem[1].running_mean)


def test_descriptors_are_float32_under_autocast():
    model = VPRModel()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert model.backbone(torch.randn(2, 3, 64, 64)).dtype == torch.bfloat16
        assert model(torch.randn(2, 3, 64, 64)).dtype == torch.float32


@pytest.mark.parametrize("name", [n for n in AGGREGATORS if n not in {"gap", "gem", "salad"}])
def test_placeholders_say_that_they_are_not_implemented(name):
    try:
        model = VPRModel(aggregation=name)
    except NotImplementedError as exc:
        assert "not implemented yet" in str(exc)
        return
    # Interface checks for the aggregation layers, once they are implemented.
    descriptors = model(torch.randn(2, 3, 224, 224))
    assert descriptors.shape == (2, model.output_dim)
    assert model.config["aggregation"] == name


class _Projection(Aggregator):
    def __init__(self, in_channels, dim=8, bias=True):
        super().__init__(in_channels)
        self.linear = torch.nn.Linear(in_channels, dim, bias=bias)

    @property
    def output_dim(self):
        return self.linear.out_features

    def forward(self, features):
        return self.linear(features.mean(dim=(2, 3)))


class _KeywordHparams(_Projection):
    def __init__(self, in_channels, **hparams):
        self_hparams = {"dim": 8, "global": "none", **hparams}
        super().__init__(in_channels, self_hparams["dim"])
        self.hparams = self_hparams


def test_registered_aggregator_defines_the_output_dim(monkeypatch):
    monkeypatch.setitem(aggregators.AGGREGATORS, "projection", _Projection)
    model = VPRModel(aggregation="projection", agg_config={"dim": 5})
    assert model.output_dim == 5
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 5)
    # Defaults are saved too, so that a checkpoint does not depend on them.
    assert model.config["agg_config"] == {"dim": 5, "bias": True}
    assert VPRModel(**model.config).config == model.config
    with pytest.raises(ValueError, match="Invalid --agg-config for projection"):
        VPRModel(aggregation="projection", agg_config={"unknown": 1})


def test_aggregator_with_keyword_hparams(monkeypatch):
    monkeypatch.setitem(aggregators.AGGREGATORS, "keyword", _KeywordHparams)
    model = VPRModel(aggregation="keyword", agg_config={"global": "gem"})
    assert model.config["agg_config"] == {"dim": 8, "global": "gem"}
    assert VPRModel(**model.config).config == model.config


def test_gap_has_no_hyperparameters():
    with pytest.raises(ValueError, match="Invalid --agg-config for gap"):
        VPRModel(agg_config={"p": 3})
