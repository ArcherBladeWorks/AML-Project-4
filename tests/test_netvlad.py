"""Unit tests for the NetVLAD aggregator."""

import numpy as np
import pytest
import torch

from models import VPRModel
from models.aggregators.netvlad import NetVLAD


def test_output_shape_and_model_unit_norm():
    agg = NetVLAD(in_channels=256, clusters=64)
    assert agg.output_dim == 64 * 256
    x = torch.randn(3, 256, 14, 14)
    raw = agg(x)
    assert raw.shape == (3, 16384)
    assert raw.dtype == torch.float32

    model = VPRModel(aggregation="netvlad", agg_config={"clusters": 8})
    assert model.output_dim == 8 * 256
    desc = model(torch.randn(2, 3, 224, 224))
    assert desc.shape == (2, 8 * 256)
    norms = torch.norm(desc, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_spatial_permutation_invariance():
    torch.manual_seed(0)
    agg = NetVLAD(in_channels=32, clusters=8)
    agg.eval()
    x = torch.randn(2, 32, 4, 5)
    hw = 4 * 5
    perm = torch.randperm(hw)
    x_perm = x.view(2, 32, hw)[:, :, perm].view(2, 32, 4, 5)

    out = agg(x)
    out_perm = agg(x_perm)
    assert torch.allclose(out, out_perm, atol=1e-5)


def test_gradients_reach_centroids_and_conv():
    torch.manual_seed(1)
    agg = NetVLAD(in_channels=16, clusters=4)
    x = torch.randn(2, 16, 3, 3)
    target = torch.randn(2, agg.output_dim)
    loss = (agg(x) - target).pow(2).sum()
    loss.backward()

    assert agg.centroids.grad is not None
    assert torch.isfinite(agg.centroids.grad).all()
    assert agg.centroids.grad.abs().sum().item() > 0.0

    assert agg.conv.weight.grad is not None
    assert torch.isfinite(agg.conv.weight.grad).all()
    assert agg.conv.weight.grad.abs().sum().item() > 0.0

    assert agg.conv.bias.grad is not None
    assert torch.isfinite(agg.conv.bias.grad).all()
    assert agg.conv.bias.grad.abs().sum().item() > 0.0


def test_init_from_features_is_deterministic():
    rng = np.random.default_rng(42)
    feats = torch.from_numpy(rng.normal(size=(120, 16)).astype(np.float32))

    agg1 = NetVLAD(in_channels=16, clusters=4, alpha=None)
    agg2 = NetVLAD(in_channels=16, clusters=4, alpha=None)
    info1 = agg1.init_from_features(feats)
    info2 = agg2.init_from_features(feats)

    assert info1["alpha"] == pytest.approx(info2["alpha"])
    assert info1["alpha"] > 0.0
    assert torch.equal(agg1.centroids, agg2.centroids)
    assert torch.equal(agg1.conv.weight, agg2.conv.weight)
    assert torch.equal(agg1.conv.bias, agg2.conv.bias)


def test_checkpoint_reload_produces_identical_descriptors(tmp_path):
    torch.manual_seed(7)
    feats = torch.randn(100, 256)
    model = VPRModel(aggregation="netvlad", agg_config={"clusters": 4}).eval()
    model.aggregator.init_from_features(feats)

    images = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        expected = model(images)

    ckpt_path = tmp_path / "netvlad_ckpt.pt"
    torch.save(
        {"model_config": model.config, "model_state_dict": model.state_dict()},
        ckpt_path,
    )

    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rebuilt = VPRModel(**loaded["model_config"]).eval()
    rebuilt.load_state_dict(loaded["model_state_dict"])
    with torch.no_grad():
        actual = rebuilt(images)

    assert torch.equal(expected, actual)


def test_zero_input_and_cpu_autocast_stability():
    agg = NetVLAD(in_channels=16, clusters=4)
    out_zero = agg(torch.zeros(2, 16, 3, 3))
    assert torch.isfinite(out_zero).all()

    x = torch.randn(2, 16, 4, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_amp = agg(x)
    assert out_amp.dtype == torch.float32
    assert torch.isfinite(out_amp).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast fp16 test requires GPU")
def test_cuda_fp16_autocast_stability():
    agg = NetVLAD(in_channels=256, clusters=64).cuda()
    x = torch.randn(2, 256, 14, 14, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out = agg(x)
    assert out.shape == (2, 16384)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
