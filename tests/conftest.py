"""Shared fixtures: synthetic dataset, offline backbone weights and substitute loss."""

import functools
import json
import os
import sys
from pathlib import Path

import pytest
import torch

TESTS_DIR = Path(__file__).resolve().parent
REPO_DIR = TESTS_DIR.parent
for path in (REPO_DIR, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import make_fake_data  # noqa: E402


@pytest.fixture(scope="session")
def fake_data(tmp_path_factory):
    """Generate the synthetic dataset once per session; return (root, manifest)."""
    root = tmp_path_factory.mktemp("fake_data")
    make_fake_data.generate(root, seed=0)
    manifest = json.loads((root / make_fake_data.MANIFEST_NAME).read_text())
    return root, manifest


def _build_without_weights(builder, *args, weights=None, **kwargs):
    return builder(*args, weights=None, **kwargs)


@pytest.fixture
def offline_weights(monkeypatch):
    """Build torchvision ResNets with random weights instead of downloading ImageNet ones.

    The smoke tests check the mechanics (shapes, checkpoints, resume, metrics),
    not accuracy. Set VPR_TEST_PRETRAINED=1 to use the real pretrained weights.
    """
    if os.environ.get("VPR_TEST_PRETRAINED") == "1":
        return
    import torchvision.models

    for name in ("resnet18", "resnet50"):
        builder = getattr(torchvision.models, name)
        monkeypatch.setattr(
            torchvision.models, name, functools.partial(_build_without_weights, builder)
        )


def _substitute_loss(descriptors, labels, margin):
    similarities = descriptors @ descriptors.T
    same_place = labels[:, None] == labels[None, :]
    return (1 - similarities[same_place]).mean() + torch.relu(
        similarities[~same_place] - margin
    ).mean()


@pytest.fixture
def substitute_loss(monkeypatch):
    """Replace ``contrastive_loss``, which is still a placeholder.

    It only makes the training loop runnable: resume, history, schedules and
    logging are tested independently of the loss.
    """
    monkeypatch.setattr("training.contrastive_loss", _substitute_loss)
