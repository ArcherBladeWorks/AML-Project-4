"""Shared fixtures: synthetic dataset and offline backbone weights."""

import functools
import json
import os
import sys
from pathlib import Path

import pytest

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
