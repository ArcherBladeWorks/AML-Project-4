"""SALAD aggregation (Sinkhorn Algorithm for Locally Aggregated Descriptors).

Izquierdo and Civera, "Optimal Transport Aggregation for Visual Place
Recognition", CVPR 2024. The official implementation is
https://github.com/serizba/salad (``models/aggregators/salad.py``).

The layer turns a convolutional feature map ``[B, C, H, W]`` into one
descriptor per image. As for every aggregator, the vector is returned without
the final L2 normalisation, which the model applies:

1. ``score``: 1x1-conv MLP, local features -> scores for ``m`` clusters (Eq. 1).
2. A learnable dustbin score ``z`` is appended as column ``m + 1`` (Eq. 2).
3. Sinkhorn in the log domain gives the transport plan ``P``: each feature
   distributes mass 1 over the clusters and the dustbin, and the target mass
   of the columns is ``[1, ..., 1, n - m]`` (Eq. 3). The dustbin column is
   then dropped.
4. ``reduce``: 1x1-conv MLP, local features -> ``l`` dimensions (Eq. 4).
5. ``V = P^T f`` (Eq. 5), intra-normalised over ``l`` for every cluster.
6. Optional global token (Eq. 6). ResNet has no class token, so it is a GeM
   pooling of the feature map followed by an MLP to ``g`` dimensions,
   L2-normalised on its own as in the official code.
7. Concatenation of the global token and the flattened clusters.

Differences from the paper text, all following the official code: dropout sits
between the first convolution and the ReLU; the dustbin score is initialised
to 1; the token branch has no dropout; the global token is normalised
separately before the concatenation; the Sinkhorn updates start from the
cluster marginals and end with the feature marginals.

The Sinkhorn solver always runs in float32, also under ``torch.autocast``.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from models.aggregators.base import Aggregator

GLOBAL_TOKENS = ("gem", "none")


def sinkhorn_assignment(scores, num_iters=3):
    """Entropic optimal transport of ``n`` features onto ``m`` clusters + dustbin.

    Args:
        scores: ``[B, n, m + 1]`` scores; the last column is the dustbin.
        num_iters: number of (column, row) normalisation rounds, at least 1.

    Returns:
        ``[B, n, m + 1]`` transport plan ``P``. The update order follows the
        official implementation (cluster marginals first, feature marginals
        last), so row sums are exactly 1 (each feature distributes its whole
        mass) and column sums converge to ``[1] * m + [n - m]`` as
        ``num_iters`` grows. With few iterations the order changes ``P``, so it
        is part of the model definition.
    """
    if num_iters < 1:
        raise ValueError(f"num_iters must be at least 1, got {num_iters}.")
    scores = scores.float()
    batch, n, m_plus_one = scores.shape
    m = m_plus_one - 1
    if n <= m:
        raise ValueError(
            f"The dustbin needs more features than clusters: n={n}, m={m}."
        )
    log_rows = scores.new_zeros(n)
    log_cols = scores.new_zeros(m_plus_one)
    log_cols[-1] = math.log(n - m)
    u = scores.new_zeros(batch, n)
    v = scores.new_zeros(batch, m_plus_one)
    for _ in range(num_iters):
        v = log_cols - torch.logsumexp(scores + u.unsqueeze(2), dim=1)
        u = log_rows - torch.logsumexp(scores + v.unsqueeze(1), dim=2)
    return torch.exp(scores + u.unsqueeze(2) + v.unsqueeze(1))


def _mlp(in_channels, hidden_dim, out_channels, dropout):
    """1x1-conv MLP: conv, dropout, ReLU, conv (official layer order)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, hidden_dim, 1),
        nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        nn.ReLU(),
        nn.Conv2d(hidden_dim, out_channels, 1),
    )


class SALAD(Aggregator):
    """SALAD aggregation over a feature map.

    Args:
        in_channels: channels ``d`` of the feature map (256 for ResNet18 conv4).
        clusters: clusters ``m``.
        cluster_dim: reduced feature dimension ``l``.
        global_token: ``"gem"`` adds a global token computed with GeM over the
            feature map; ``"none"`` leaves it out.
        global_dim: dimension ``g`` of the global token (used with ``"gem"``).
        sinkhorn_iters: Sinkhorn rounds.
        dropout: dropout rate inside the score and reduction MLPs.
        hidden_dim: hidden width of the three MLPs.
        gem_p: initial GeM exponent of the global token (learnable).
    """

    def __init__(
        self,
        in_channels,
        clusters=64,
        cluster_dim=128,
        global_token="gem",
        global_dim=256,
        sinkhorn_iters=3,
        dropout=0.3,
        hidden_dim=512,
        gem_p=3.0,
    ):
        super().__init__(in_channels)
        if global_token not in GLOBAL_TOKENS:
            raise ValueError(
                f"global_token must be one of {GLOBAL_TOKENS}, got {global_token!r}."
            )
        for name, value in (
            ("clusters", clusters),
            ("cluster_dim", cluster_dim),
            ("global_dim", global_dim),
            ("sinkhorn_iters", sinkhorn_iters),
            ("hidden_dim", hidden_dim),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        if gem_p <= 0.0:
            raise ValueError(f"gem_p must be positive, got {gem_p}.")
        self.num_clusters = clusters
        self.cluster_dim = cluster_dim
        self.global_token = global_token
        self.global_dim = global_dim
        self.sinkhorn_iters = sinkhorn_iters

        self.score = _mlp(in_channels, hidden_dim, clusters, dropout)
        self.reduce = _mlp(in_channels, hidden_dim, cluster_dim, dropout)
        self.dustbin = nn.Parameter(torch.tensor(1.0))
        if global_token == "gem":
            self.gem_p = nn.Parameter(torch.tensor(float(gem_p)))
            self.token = nn.Sequential(
                nn.Linear(in_channels, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, global_dim),
            )
        # Running dustbin mass of the training steps of the epoch (not saved).
        self._mass_sum = None
        self._mass_count = 0

    @property
    def output_dim(self):
        """Descriptor size: ``m * l`` plus ``g`` when the global token is used."""
        extra = self.global_dim if self.global_token == "gem" else 0
        return self.num_clusters * self.cluster_dim + extra

    def _check(self, features):
        if features.ndim != 4 or features.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected a feature map [B, {self.in_channels}, H, W], "
                f"got {tuple(features.shape)}."
            )

    def _plan(self, scores):
        """Transport plan ``[B, n, m + 1]`` from conv scores ``[B, m, H, W]``."""
        with torch.autocast(device_type=scores.device.type, enabled=False):
            scores = scores.float().flatten(2).transpose(1, 2)
            dustbin = self.dustbin.float().expand(scores.shape[0], scores.shape[1], 1)
            augmented = torch.cat([scores, dustbin], dim=2)
            return sinkhorn_assignment(augmented, self.sinkhorn_iters)

    def assignments(self, features):
        """Assignments of every spatial position, dustbin included.

        Returns ``[B, m + 1, H, W]`` in float32: channel ``j < m`` is the mass
        sent to cluster ``j``, the last channel is the mass sent to the
        dustbin. ``1 - last channel`` is the informative-feature heatmap.
        Call it in ``eval()`` mode, optionally under ``torch.no_grad()``.
        """
        self._check(features)
        height, width = features.shape[-2:]
        plan = self._plan(self.score(features))
        return plan.transpose(1, 2).reshape(features.shape[0], -1, height, width)

    def _global_token(self, features):
        with torch.autocast(device_type=features.device.type, enabled=False):
            x = features.float().clamp(min=1e-6)
            p = self.gem_p.clamp(min=1e-6)
            pooled = x.pow(p).mean(dim=(-2, -1)).pow(1.0 / p)
            return F.normalize(self.token(pooled), p=2, dim=-1)

    def _accumulate_dustbin_mass(self, plan):
        """Add the mean share of features sent to the dustbin (no host sync)."""
        with torch.no_grad():
            share = plan[..., -1].sum(dim=1).mean() / plan.shape[1]
        self._mass_sum = share if self._mass_sum is None else self._mass_sum + share
        self._mass_count += 1

    def forward(self, features):
        """``[B, C, H, W]`` feature map -> ``[B, output_dim]`` descriptor.

        The vector is the concatenation of the L2-normalised global token and
        the intra-normalised clusters, so its norm is ``sqrt(m)`` or
        ``sqrt(m + 1)``; it is not globally normalised.
        """
        self._check(features)
        full_plan = self._plan(self.score(features))
        if self.training:
            self._accumulate_dustbin_mass(full_plan)
        plan = full_plan[..., : self.num_clusters]
        reduced = self.reduce(features)
        with torch.autocast(device_type=features.device.type, enabled=False):
            reduced = reduced.float().flatten(2)  # [B, l, n]
            clusters = torch.einsum("bnm,bln->blm", plan, reduced)
            clusters = F.normalize(clusters, p=2, dim=1).flatten(1)  # intra-norm
            parts = [clusters]
            if self.global_token == "gem":
                parts.insert(0, self._global_token(features))
            return torch.cat(parts, dim=1)

    def epoch_stats(self):
        """Dustbin score ``z``, GeM exponent and mean dustbin mass of the epoch.

        ``dustbin_mass`` is the average fraction of the features (0 to 1) sent
        to the dustbin over the training steps since the previous call.
        """
        stats = {"dustbin_score": self.dustbin.item()}
        if self.global_token == "gem":
            stats["global_gem_p"] = self.gem_p.clamp(min=1e-6).item()
        if self._mass_count:
            stats["dustbin_mass"] = (self._mass_sum / self._mass_count).item()
        self._mass_sum, self._mass_count = None, 0
        return stats
