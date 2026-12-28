"""Unit tests for GeM pooling."""

import pytest
import torch

from models import VPRModel
from models.aggregators.gap import GAP
from models.aggregators.gem import GeM


def _positive_features(channels=16):
    generator = torch.Generator().manual_seed(0)
    return torch.rand(2, channels, 14, 14, generator=generator) + 0.1


def test_model_interface_and_default_hyperparameters():
    model = VPRModel(aggregation="gem")
    assert model.output_dim == 256
    descriptors = model(torch.randn(2, 3, 224, 224))
    assert descriptors.shape == (2, 256)
    assert torch.allclose(descriptors.norm(dim=1), torch.ones(2))
    assert model.config["agg_config"] == {"p_init": 3.0, "learn_p": True, "eps": 1e-6}
    assert [p.numel() for p in model.aggregator.parameters()] == [1]


def test_p_equal_to_one_is_average_pooling():
    features = _positive_features()
    assert torch.allclose(GeM(16, p_init=1.0)(features), GAP(16)(features))


def test_large_p_approaches_max_pooling():
    features = _positive_features()
    maximum = features.amax(dim=(2, 3))
    errors = []
    for p in (1.0, 3.0, 10.0, 100.0):
        pooled = GeM(16, p_init=p)(features)
        assert (pooled <= maximum).all()
        errors.append((maximum - pooled).max().item())
    assert errors == sorted(errors, reverse=True)
    # With N positions the generalized mean is at least max * N^(-1/p).
    assert (pooled >= maximum * (14 * 14) ** (-1 / 100) * (1 - 1e-5)).all()


def test_gradient_reaches_p():
    aggregator = GeM(16)
    aggregator(_positive_features()).sum().backward()
    # The generalized mean increases with p.
    assert torch.isfinite(aggregator.p.grad) and aggregator.p.grad > 0


def test_fixed_p_is_saved_but_not_trained():
    aggregator = GeM(16, p_init=2.0, learn_p=False)
    assert not aggregator.p.requires_grad
    assert aggregator.state_dict()["p"] == 2.0


@pytest.mark.parametrize("zero_channels", [1, 16])
def test_zero_features_give_finite_values_and_gradients(zero_channels):
    features = _positive_features()
    features[:, :zero_channels] = 0
    features.requires_grad_()
    aggregator = GeM(16)
    descriptors = aggregator(features)
    descriptors.sum().backward()
    for values in (descriptors, features.grad, aggregator.p.grad):
        assert torch.isfinite(values).all()


def test_power_is_computed_in_float32_under_autocast():
    # 50^3 is above the largest float16 value.
    features = torch.full((2, 4, 3, 3), 50.0, dtype=torch.float16)
    with torch.autocast("cpu", dtype=torch.float16):
        descriptors = GeM(4)(features)
    assert descriptors.dtype == torch.float32
    assert torch.allclose(descriptors, torch.full((2, 4), 50.0))


def test_epoch_stats_report_the_current_p():
    aggregator = GeM(16)
    assert aggregator.epoch_stats() == {"p": 3.0}
    with torch.no_grad():
        aggregator.p.fill_(2.5)
    assert aggregator.epoch_stats() == {"p": 2.5}
