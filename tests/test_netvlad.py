"""Unit tests for the NetVLAD aggregator."""

import numpy as np
import pytest
import torch

from models.aggregators.netvlad import NetVLAD


def test_output_shape_and_unit_norm():
    model = NetVLAD(in_channels=256, clusters=64)
    assert model.output_dim == 64 * 256
    x = torch.randn(3, 256, 14, 14)
    out = model(x)
    assert out.shape == (3, 16384)
    norms = torch.norm(out, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_spatial_permutation_invariance():
    torch.manual_seed(0)
    model = NetVLAD(in_channels=32, clusters=8)
    model.eval()
    x = torch.randn(2, 32, 4, 5)
    hw = 4 * 5
    perm = torch.randperm(hw)
    x_perm = x.view(2, 32, hw)[:, :, perm].view(2, 32, 4, 5)

    out = model(x)
    out_perm = model(x_perm)
    assert torch.allclose(out, out_perm, atol=1e-5)


def test_gradients_reach_centroids_and_conv():
    torch.manual_seed(1)
    model = NetVLAD(in_channels=16, clusters=4)
    x = torch.randn(2, 16, 3, 3)
    target = torch.randn(2, model.output_dim)
    loss = (model(x) - target).pow(2).sum()
    loss.backward()

    assert model.centroids.grad is not None
    assert torch.isfinite(model.centroids.grad).all()
    assert model.centroids.grad.abs().sum().item() > 0.0

    assert model.conv.weight.grad is not None
    assert torch.isfinite(model.conv.weight.grad).all()
    assert model.conv.weight.grad.abs().sum().item() > 0.0

    assert model.conv.bias.grad is not None
    assert torch.isfinite(model.conv.bias.grad).all()
    assert model.conv.bias.grad.abs().sum().item() > 0.0


def test_init_from_features_and_cache_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    feats = rng.normal(size=(120, 16)).astype(np.float32)

    model = NetVLAD(in_channels=16, clusters=4, alpha=None)
    info = model.init_from_features(feats, seed=42, niter=20)
    assert info["clusters"] == 4
    assert info["in_channels"] == 16
    assert info["num_features"] == 120
    assert info["alpha"] > 0.0
    assert info["backend"] in {"faiss", "sklearn"}

    x = torch.randn(2, 16, 4, 4)
    out_before = model(x)
    norms = torch.norm(out_before, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    cache_file = tmp_path / "centroids.pt"
    torch.save(
        {"centroids": model.centroids.detach().cpu(), "alpha": model.alpha},
        cache_file,
    )

    reloaded = NetVLAD(in_channels=16, clusters=4, alpha=None)
    reloaded.load_centroids(cache_file)
    out_after = reloaded(x)
    assert torch.allclose(out_before, out_after, atol=1e-5)


def test_zero_input_stability():
    model = NetVLAD(in_channels=16, clusters=4)
    x = torch.zeros(2, 16, 3, 3)
    out = model(x)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast fp16 test requires GPU")
def test_cuda_fp16_autocast_stability():
    model = NetVLAD(in_channels=256, clusters=64).cuda()
    x = torch.randn(2, 256, 14, 14, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out = model(x)
    assert out.shape == (2, 16384)
    assert torch.isfinite(out).all()
