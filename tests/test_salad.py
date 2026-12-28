"""Unit tests for the SALAD aggregation layer."""

import math

import pytest
import torch
import torch.nn.functional as F

from models import AGGREGATORS, Aggregator, VPRModel
from models.aggregators import build_aggregator
from models.aggregators.salad import SALAD, sinkhorn_assignment

D, H, W = 256, 14, 14
N, M = H * W, 64


@pytest.fixture
def features():
    generator = torch.Generator().manual_seed(0)
    return torch.rand(3, D, H, W, generator=generator)


def _model(**kwargs):
    torch.manual_seed(0)
    return SALAD(in_channels=D, **kwargs).eval()


def _scores(batch=2, scale=3.0):
    generator = torch.Generator().manual_seed(1)
    return scale * torch.randn(batch, N, M + 1, generator=generator)


def _target_columns():
    target = torch.ones(M + 1)
    target[-1] = N - M
    return target


def test_sinkhorn_marginals_converge():
    plan = sinkhorn_assignment(_scores(), num_iters=200)
    assert plan.shape == (2, N, M + 1)
    torch.testing.assert_close(plan.sum(2), torch.ones(2, N), atol=1e-4, rtol=0)
    torch.testing.assert_close(
        plan.sum(1), _target_columns().expand(2, -1), atol=1e-3, rtol=1e-4
    )


def test_sinkhorn_default_iterations_rows_exact_and_mass_conserved():
    plan = sinkhorn_assignment(_scores(), num_iters=3)
    torch.testing.assert_close(plan.sum(2), torch.ones(2, N), atol=1e-5, rtol=0)
    torch.testing.assert_close(plan.sum((1, 2)), torch.full((2,), float(N)), rtol=1e-5, atol=0)
    assert (plan >= 0).all()


def _reference_plan(scores, num_iters):
    """Official convention: clusters on dim 1, masses scaled by 1 / (n + m)."""
    s = scores.transpose(1, 2)  # [B, m + 1, n]
    batch, m_plus_one, n = s.shape
    m = m_plus_one - 1
    norm = -math.log(n + m)
    log_a = torch.full((batch, m_plus_one), norm)
    log_a[:, -1] += math.log(n - m)
    log_b = torch.full((batch, n), norm)
    u, v = torch.zeros_like(log_a), torch.zeros_like(log_b)
    for _ in range(num_iters):
        u = log_a - torch.logsumexp(s + v.unsqueeze(1), dim=2)
        v = log_b - torch.logsumexp(s + u.unsqueeze(2), dim=1)
    return torch.exp(s + u.unsqueeze(2) + v.unsqueeze(1) - norm).transpose(1, 2)


@pytest.mark.parametrize("scale", [0.1, 3.0, 10.0])
@pytest.mark.parametrize("num_iters", [1, 3, 10])
def test_sinkhorn_matches_official_update_order(scale, num_iters):
    scores = _scores(scale=scale)
    torch.testing.assert_close(
        sinkhorn_assignment(scores, num_iters),
        _reference_plan(scores, num_iters),
        atol=1e-5,
        rtol=1e-4,
    )


def test_sinkhorn_requires_more_features_than_clusters():
    with pytest.raises(ValueError):
        sinkhorn_assignment(torch.zeros(1, M, M + 1), num_iters=3)


def test_output_shape_and_norm(features):
    model = _model()
    assert isinstance(model, Aggregator)
    out = model(features)
    assert model.output_dim == 64 * 128 + 256 == 8448
    assert out.shape == (3, 8448)
    assert out.dtype == torch.float32
    # Unit-norm global token + 64 unit-norm clusters; VPRModel applies the final L2.
    torch.testing.assert_close(
        out.norm(dim=1), torch.full((3,), 65.0**0.5), atol=1e-4, rtol=0
    )
    unit = F.normalize(out, dim=1)
    torch.testing.assert_close(unit.norm(dim=1), torch.ones(3), atol=1e-5, rtol=0)


def test_without_global_token(features):
    model = _model(global_token="none")
    out = model(features)
    assert model.output_dim == 64 * 128
    assert out.shape == (3, 8192)
    torch.testing.assert_close(
        out.norm(dim=1), torch.full((3,), 8.0), atol=1e-4, rtol=0
    )


def test_intra_normalisation_of_clusters(features):
    model = _model(global_token="none")
    out = model(features)[0].reshape(128, 64)  # [l, m], cluster-wise unit norm
    torch.testing.assert_close(out.norm(dim=0), torch.ones(64), atol=1e-5, rtol=0)


def test_registry_and_vpr_model_config_roundtrip():
    assert AGGREGATORS["salad"] is SALAD
    agg, resolved = build_aggregator(
        "salad", D, {"clusters": 32, "cluster_dim": 64, "global_token": "none"}
    )
    assert agg.output_dim == 32 * 64
    assert resolved["clusters"] == 32 and resolved["global_token"] == "none"

    vpr = VPRModel(
        aggregation="salad",
        agg_config={"clusters": 16, "cluster_dim": 32, "global_token": "gem"},
    ).eval()
    assert vpr.output_dim == 16 * 32 + 256
    descriptors = vpr(torch.randn(2, 3, 224, 224))
    assert descriptors.shape == (2, vpr.output_dim)
    torch.testing.assert_close(descriptors.norm(dim=1), torch.ones(2), atol=1e-5, rtol=0)
    assert VPRModel(**vpr.config).config == vpr.config

    with pytest.raises(ValueError, match="Invalid --agg-config for salad"):
        VPRModel(aggregation="salad", agg_config={"num_clusters": 64})


def test_assignments_include_dustbin(features):
    model = _model()
    plan = model.assignments(features)
    assert plan.shape == (3, M + 1, H, W)
    assert plan.dtype == torch.float32
    assert (plan >= 0).all()
    # Every spatial position distributes exactly mass 1 over clusters + dustbin.
    torch.testing.assert_close(plan.sum(dim=1), torch.ones(3, H, W), atol=1e-5, rtol=0)
    torch.testing.assert_close(plan.sum(dim=(1, 2, 3)), torch.full((3,), float(N)), rtol=1e-5, atol=0)


def test_epoch_stats_tracks_training_dustbin_mass_only(features):
    model = _model()
    # Eval passes must not accumulate dustbin mass.
    model(features)
    stats_before = model.epoch_stats()
    assert set(stats_before) == {"dustbin_score", "global_gem_p"}
    assert stats_before["dustbin_score"] == pytest.approx(1.0)

    model.train()
    model(features)
    stats_train = model.epoch_stats()
    assert set(stats_train) == {"dustbin_score", "global_gem_p", "dustbin_mass"}
    assert 0.0 < stats_train["dustbin_mass"] < 1.0
    # Calling epoch_stats resets the accumulator until the next training step.
    assert "dustbin_mass" not in model.epoch_stats()

    no_global = _model(global_token="none").train()
    no_global(features)
    assert set(no_global.epoch_stats()) == {"dustbin_score", "dustbin_mass"}


def test_gradient_reaches_dustbin_and_weights(features):
    model = _model()
    out = model(features)
    target = torch.randn_like(out)
    (out * target).sum().backward()
    assert model.dustbin.grad is not None and model.dustbin.grad.abs() > 0
    assert model.score[0].weight.grad.abs().sum() > 0
    assert model.reduce[0].weight.grad.abs().sum() > 0
    assert model.gem_p.grad is not None
    assert model.token[0].weight.grad.abs().sum() > 0


def test_batch_of_one_and_determinism_in_eval(features):
    model = _model()
    single = model(features[:1])
    assert single.shape == (1, 8448)
    torch.testing.assert_close(single, model(features[:1]))


@pytest.mark.parametrize("global_token", ["gem", "none"])
def test_state_dict_reload_for_both_global_token_modes(global_token):
    torch.manual_seed(0)
    original = VPRModel(
        aggregation="salad",
        agg_config={"clusters": 16, "cluster_dim": 32, "global_token": global_token},
    ).eval()
    reloaded = VPRModel(**original.config).eval()
    reloaded.load_state_dict(original.state_dict())

    generator = torch.Generator().manual_seed(3)
    images = torch.randn(2, 3, 224, 224, generator=generator)
    with torch.no_grad():
        assert torch.equal(original(images), reloaded(images))


def test_spatial_permutation_invariance(features):
    model = _model()
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(4))
    permuted = features.flatten(2)[..., perm].reshape_as(features)

    torch.testing.assert_close(model(features), model(permuted), atol=1e-5, rtol=1e-5)
    expected_plan = model.assignments(features).flatten(2)[..., perm].reshape(3, M + 1, H, W)
    torch.testing.assert_close(
        model.assignments(permuted), expected_plan, atol=1e-5, rtol=1e-5
    )


def test_zero_features_and_extreme_sinkhorn_scores():
    extreme_plan = sinkhorn_assignment(_scores(scale=500.0), num_iters=3)
    assert torch.isfinite(extreme_plan).all()
    # At |scores| ~ 1500, float32 ULP in scores + u + v is ~1e-4.
    torch.testing.assert_close(extreme_plan.sum(2), torch.ones(2, N), atol=1e-3, rtol=0)

    model = _model()
    zeros = torch.zeros(2, D, H, W, requires_grad=True)
    out = model(zeros)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(zeros.grad).all()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )

    # Even if optimizer steps push gem_p <= 0, clamping prevents 1/0 or Inf.
    with torch.no_grad():
        model.gem_p.fill_(-2.0)
    assert torch.isfinite(model(torch.rand(2, D, H, W))).all()


def test_invalid_arguments(features):
    with pytest.raises(ValueError):
        SALAD(D, global_token="cls")
    for bad_kwarg in (
        {"sinkhorn_iters": 0},
        {"clusters": 0},
        {"cluster_dim": 0},
        {"global_dim": 0},
        {"hidden_dim": 0},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"gem_p": 0.0},
        {"gem_p": -1.0},
    ):
        with pytest.raises(ValueError):
            SALAD(D, **bad_kwarg)
    with pytest.raises(ValueError):
        _model()(features[:, :10])
    with pytest.raises(ValueError):
        _model()(torch.rand(1, D, 8, 8))  # n = 64 is not larger than m = 64


def _autocast_cases():
    cases = [("cpu", torch.bfloat16), ("cpu", torch.float16)]
    if torch.cuda.is_available():
        cases.append(("cuda", torch.float16))
    return cases


@pytest.mark.parametrize("device,dtype", _autocast_cases())
def test_no_nan_under_autocast(device, dtype):
    model = _model().to(device).train()
    generator = torch.Generator().manual_seed(2)
    # Large activations stress exp() and the half-precision convolutions.
    inputs = (50.0 * torch.rand(2, D, H, W, generator=generator)).to(device)
    try:
        with torch.autocast(device_type=device, dtype=dtype):
            out = model(inputs)
            plan = model.assignments(inputs)
    except RuntimeError as error:  # half-precision autocast unsupported on this CPU
        pytest.skip(f"{dtype} autocast not available on {device}: {error}")
    assert torch.isfinite(out).all() and torch.isfinite(plan).all()
    assert out.dtype == torch.float32 and plan.dtype == torch.float32
    out.sum().backward()
    assert torch.isfinite(model.dustbin.grad)
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
