"""Contrastive loss: comparison with pytorch-metric-learning and limit cases."""

import pytest
import torch
import torch.nn.functional as F
from pytorch_metric_learning.distances import CosineSimilarity
from pytorch_metric_learning.losses import ContrastiveLoss

from utils import contrastive_loss, pair_statistics, summarize_pairs


def _value_and_gradient(loss_function, descriptors, labels):
    descriptors = descriptors.clone().requires_grad_()
    loss = loss_function(descriptors, labels)
    loss.backward()
    return loss.detach(), descriptors.grad


def _check_against_reference(descriptors, labels, margin):
    reference = ContrastiveLoss(pos_margin=1, neg_margin=margin, distance=CosineSimilarity())
    expected, expected_gradient = _value_and_gradient(reference, descriptors, labels)
    loss, gradient = _value_and_gradient(
        lambda d, y: contrastive_loss(d, y, margin), descriptors, labels
    )
    assert loss.dtype == torch.float32 and loss.ndim == 0
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(loss, expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(gradient, expected_gradient, atol=1e-5, rtol=0)
    return loss, gradient


@pytest.mark.parametrize("margin", [0.0, 0.5, 0.9])
@pytest.mark.parametrize("spread", [0.3, 1.0, 3.0])
@pytest.mark.parametrize("seed", range(3))
def test_matches_the_reference_on_random_batches(seed, spread, margin):
    generator = torch.Generator().manual_seed(seed)
    # A direction shared by all places makes many pairs exceed the margin.
    shared = torch.randn(1, 64, generator=generator)
    places = shared + torch.randn(16, 64, generator=generator)
    noise = spread * torch.randn(64, 64, generator=generator)
    descriptors = places.repeat_interleave(4, dim=0) + noise
    _check_against_reference(descriptors, torch.arange(16).repeat_interleave(4), margin)
    # Places with a different number of images, in random order.
    _check_against_reference(descriptors, torch.randint(20, (64,), generator=generator), margin)


def test_hand_computed_value():
    descriptors = torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.8, 0.6], [0.0, 1.0]])
    labels = torch.tensor([0, 0, 1, 1])
    # Same place: 1 - 0.6 twice. Different places: 0.8, 0.0, 0.96 and 0.8, of
    # which three exceed the margin.
    expected = 0.4 + (0.3 + 0.46 + 0.3) / 3
    assert contrastive_loss(descriptors, labels, 0.5).item() == pytest.approx(expected, abs=1e-6)
    summary = summarize_pairs(2 * pair_statistics(descriptors, labels, 0.5))
    assert summary == {
        "same_place_similarity": 0.6,
        "different_places_similarity": 0.64,
        "different_places_above_margin": 0.75,
    }


def test_no_pair_of_different_places_above_the_margin():
    # Two orthogonal places: only the pairs of the same place contribute.
    descriptors = torch.tensor(
        [[1.0, 0.1, 0, 0], [1.0, -0.1, 0, 0], [0, 0, 1.0, 0.1], [0, 0, 1.0, -0.1]]
    )
    labels = torch.tensor([0, 0, 1, 1])
    loss, gradient = _check_against_reference(descriptors, labels, 0.5)
    assert loss > 0 and gradient.abs().sum() > 0


def test_no_contributing_pair_at_all():
    descriptors = torch.eye(4)[[0, 0, 1, 1]]
    loss, gradient = _check_against_reference(descriptors, torch.tensor([0, 0, 1, 1]), 0.5)
    assert loss == 0 and torch.equal(gradient, torch.zeros_like(gradient))


def test_batch_with_one_place():
    descriptors = torch.randn(4, 8, generator=torch.Generator().manual_seed(0))
    labels = torch.zeros(4, dtype=torch.long)
    loss, _ = _check_against_reference(descriptors, labels, 0.5)
    assert loss > 0
    summary = summarize_pairs(pair_statistics(descriptors, labels, 0.5))
    assert summary["different_places_similarity"] is None
    assert summary["different_places_above_margin"] is None


def test_identical_descriptors():
    descriptors = torch.randn(1, 8, generator=torch.Generator().manual_seed(0)).repeat(6, 1)
    loss, _ = _check_against_reference(descriptors, torch.tensor([0, 0, 0, 1, 1, 1]), 0.5)
    assert loss.item() == pytest.approx(0.5, abs=1e-5)


def test_loss_is_float32_under_autocast():
    descriptors = F.normalize(torch.randn(16, 32, generator=torch.Generator().manual_seed(0)))
    labels = torch.arange(4).repeat_interleave(4)
    expected = contrastive_loss(descriptors, labels, 0.0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = contrastive_loss(descriptors, labels, 0.0)
        statistics = pair_statistics(descriptors, labels, 0.0)
    assert loss.dtype == torch.float32 and torch.equal(loss, expected)
    assert torch.equal(statistics, pair_statistics(descriptors, labels, 0.0))


def test_minimization_separates_the_places():
    generator = torch.Generator().manual_seed(0)
    descriptors = (1 + torch.randn(16, 8, generator=generator)).requires_grad_()
    labels = torch.arange(4).repeat_interleave(4)
    optimizer = torch.optim.Adam([descriptors], lr=0.05)
    for _ in range(200):
        optimizer.zero_grad()
        contrastive_loss(descriptors, labels, 0.5).backward()
        optimizer.step()
    summary = summarize_pairs(pair_statistics(descriptors, labels, 0.55))
    assert summary["same_place_similarity"] > 0.95
    assert summary["different_places_above_margin"] == 0
