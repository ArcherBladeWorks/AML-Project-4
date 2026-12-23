"""NetVLAD feature aggregation layer for Visual Place Recognition.

Reference:
    Arandjelovic et al., "NetVLAD: CNN architecture for weakly supervised place
    recognition", CVPR 2016.
    Implementation follows the soft-assignment reformulation and centroid
    initialization strategy used in gmberton/deep-visual-geo-localization-benchmark.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.aggregators.base import Aggregator

logger = logging.getLogger(__name__)


def _compute_data_alpha(
    descriptors: np.ndarray,
    centroids: np.ndarray,
    target_prob: float = 0.01,
) -> float:
    """Estimate the softmax scale alpha from descriptor-to-centroid distances.

    Uses squared Euclidean distances to the two nearest centroids on a random
    subset of descriptors so that the second-nearest assignment receives
    roughly ``target_prob`` relative weight compared to the nearest one.
    """
    if centroids.shape[0] < 2:
        return 100.0

    # Sample if the descriptor matrix is very large to keep memory bounded.
    max_samples = 50000
    if descriptors.shape[0] > max_samples:
        rng = np.random.default_rng(0)
        idx = rng.choice(descriptors.shape[0], size=max_samples, replace=False)
        sample = descriptors[idx]
    else:
        sample = descriptors

    # Squared Euclidean distance: ||x||^2 + ||c||^2 - 2 x @ c^T
    x_norm = np.sum(sample * sample, axis=1, keepdims=True)
    c_norm = np.sum(centroids * centroids, axis=1, keepdims=True).T
    dists = np.maximum(x_norm + c_norm - 2.0 * (sample @ centroids.T), 0.0)
    nearest_two = np.partition(dists, kth=1, axis=1)[:, :2]
    nearest_two.sort(axis=1)
    gaps = nearest_two[:, 1] - nearest_two[:, 0]
    mean_gap = float(np.mean(gaps))
    if mean_gap <= 1e-12:
        logger.warning(
            "Degenerate mean distance gap (%.3e) when computing NetVLAD alpha; "
            "falling back to alpha=100.0.",
            mean_gap,
        )
        return 100.0
    return float(-np.log(target_prob) / mean_gap)


def _run_kmeans(
    descriptors: np.ndarray,
    clusters: int,
    seed: int = 42,
    niter: int = 100,
) -> tuple[np.ndarray, str]:
    """Run k-means clustering using faiss when available, else scikit-learn."""
    descriptors = np.ascontiguousarray(descriptors, dtype=np.float32)
    num_samples, dim = descriptors.shape
    if num_samples < clusters:
        raise ValueError(
            f"Need at least {clusters} descriptors for k-means, got {num_samples}."
        )

    try:
        import faiss  # type: ignore[import-not-found]

        kmeans = faiss.Kmeans(
            dim,
            clusters,
            niter=niter,
            verbose=False,
            seed=seed,
            gpu=False,
        )
        kmeans.train(descriptors)
        centroids = np.asarray(kmeans.centroids, dtype=np.float32)
        return centroids, "faiss"
    except ImportError:
        from sklearn.cluster import MiniBatchKMeans

        batch_size = min(1024, max(clusters, num_samples // 10))
        kmeans = MiniBatchKMeans(
            n_clusters=clusters,
            batch_size=batch_size,
            max_iter=niter,
            random_state=seed,
            n_init="auto",
        )
        kmeans.fit(descriptors)
        centroids = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
        return centroids, "sklearn"


class NetVLAD(Aggregator):
    """Differentiable VLAD aggregation layer with intra- and L2-normalization.

    Args:
        in_channels: Channel dimension ``C`` of the input feature map.
        clusters: Number of visual-word clusters ``K``.
        alpha: Softmax inverse-temperature parameter. If ``None``, a default of
            ``100.0`` is used until ``init_from_features`` estimates it from
            training descriptors.
        normalize_input: If ``True``, L2-normalize local descriptors along the
            channel dimension before soft assignment and residual aggregation.
        eps: Small constant for numerical stability in normalizations.
    """

    def __init__(
        self,
        in_channels: int,
        clusters: int = 64,
        alpha: float | None = None,
        normalize_input: bool = True,
        eps: float = 1e-12,
    ) -> None:
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}.")
        if clusters <= 0:
            raise ValueError(f"clusters must be positive, got {clusters}.")
        if alpha is not None and alpha <= 0:
            raise ValueError(f"alpha must be positive when provided, got {alpha}.")
        super().__init__(int(in_channels))

        self.clusters = int(clusters)
        self.fixed_alpha = float(alpha) if alpha is not None else None
        self.alpha = float(alpha) if alpha is not None else 100.0
        self.normalize_input = bool(normalize_input)
        self.eps = float(eps)

        self.conv = nn.Conv2d(self.in_channels, self.clusters, kernel_size=1, bias=True)
        self.centroids = nn.Parameter(torch.empty(self.clusters, self.in_channels))
        nn.init.normal_(self.centroids, mean=0.0, std=1.0)
        if self.normalize_input:
            with torch.no_grad():
                self.centroids.copy_(F.normalize(self.centroids, p=2, dim=1, eps=self.eps))
        self._init_conv_from_centroids()

    @property
    def output_dim(self) -> int:
        return self.clusters * self.in_channels

    def _init_conv_from_centroids(self) -> None:
        """Synchronize the 1x1 assignment conv with centroids and alpha.

        Sets weights to ``2 * alpha * c_k`` and bias to ``-alpha * ||c_k||^2``,
        which makes softmax(w_k^T x + b_k) equal to
        softmax(-alpha * ||x - c_k||^2).
        """
        with torch.no_grad():
            centroids = self.centroids.detach().float()
            weight = (2.0 * self.alpha * centroids).view(
                self.clusters, self.in_channels, 1, 1
            )
            bias = -self.alpha * torch.sum(centroids * centroids, dim=1)
            self.conv.weight.copy_(weight.to(self.conv.weight.dtype))
            self.conv.bias.copy_(bias.to(self.conv.bias.dtype))

    @torch.no_grad()
    def init_from_features(
        self,
        feats: torch.Tensor | np.ndarray,
        seed: int = 42,
        niter: int = 100,
    ) -> dict[str, Any]:
        """Initialize centroids (and optionally alpha) with k-means.

        Args:
            feats: Local feature vectors of shape ``[N, in_channels]``,
                extracted strictly from the training split.
            seed: Random seed for k-means.
            niter: Maximum k-means iterations.

        Returns:
            Dictionary describing the initialization (alpha, backend, counts).
        """
        if isinstance(feats, torch.Tensor):
            descriptors = feats.detach().float().cpu().numpy()
        else:
            descriptors = np.asarray(feats, dtype=np.float32)

        if descriptors.ndim != 2 or descriptors.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected features of shape [N, {self.in_channels}], "
                f"got {tuple(descriptors.shape)}."
            )

        if self.normalize_input:
            norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
            descriptors = descriptors / np.maximum(norms, self.eps)

        centroids_np, backend = _run_kmeans(
            descriptors,
            clusters=self.clusters,
            seed=seed,
            niter=niter,
        )
        if self.normalize_input:
            norms = np.linalg.norm(centroids_np, axis=1, keepdims=True)
            centroids_np = centroids_np / np.maximum(norms, self.eps)

        if self.fixed_alpha is None:
            self.alpha = _compute_data_alpha(descriptors, centroids_np)
        else:
            self.alpha = self.fixed_alpha

        centroids_tensor = torch.from_numpy(centroids_np).to(
            device=self.centroids.device,
            dtype=self.centroids.dtype,
        )
        self.centroids.copy_(centroids_tensor)
        self._init_conv_from_centroids()

        return {
            "alpha": self.alpha,
            "backend": backend,
            "num_features": int(descriptors.shape[0]),
            "clusters": self.clusters,
            "in_channels": self.in_channels,
        }

    @torch.no_grad()
    def load_centroids(self, path: str | Path) -> dict[str, Any]:
        """Load cached centroids and alpha saved by ``scripts/netvlad_init.py``."""
        payload = torch.load(Path(path), map_location=self.centroids.device, weights_only=False)
        centroids = payload["centroids"]
        if centroids.shape != self.centroids.shape:
            raise ValueError(
                f"Cached centroid shape {tuple(centroids.shape)} does not match "
                f"expected {tuple(self.centroids.shape)}."
            )
        self.centroids.copy_(centroids.to(device=self.centroids.device, dtype=self.centroids.dtype))
        if self.fixed_alpha is None and "alpha" in payload:
            self.alpha = float(payload["alpha"])
        elif self.fixed_alpha is not None:
            self.alpha = self.fixed_alpha
        self._init_conv_from_centroids()
        return payload

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate a spatial feature map ``[B, C, H, W]`` into ``[B, K*C]``.

        Computes residuals in float32 for numerical stability under mixed
        precision, applies intra-normalization per cluster, flattens, and
        applies final L2 normalization.
        """
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected input tensor [B, {self.in_channels}, H, W], "
                f"got {tuple(x.shape)}."
            )

        batch_size, channels, _, _ = x.shape
        x_fp32 = x.float()
        if self.normalize_input:
            x_fp32 = F.normalize(x_fp32, p=2, dim=1, eps=self.eps)

        # Soft assignments via 1x1 conv (executed in fp32 for stability).
        conv_w = self.conv.weight.float()
        conv_b = self.conv.bias.float()
        logits = F.conv2d(x_fp32, conv_w, conv_b)
        soft_assign = F.softmax(logits.view(batch_size, self.clusters, -1), dim=1)

        # Memory-efficient residual sum:
        # sum_i a_{i,k} (x_i - c_k) = (sum_i a_{i,k} x_i) - (sum_i a_{i,k}) c_k
        x_flat = x_fp32.view(batch_size, channels, -1)  # [B, C, HW]
        weighted_sum = torch.bmm(x_flat, soft_assign.transpose(1, 2))  # [B, C, K]
        weighted_sum = weighted_sum.transpose(1, 2)  # [B, K, C]

        assign_mass = soft_assign.sum(dim=-1, keepdim=True)  # [B, K, 1]
        centroids = self.centroids.float().unsqueeze(0)  # [1, K, C]
        vlad = weighted_sum - assign_mass * centroids  # [B, K, C]

        # Intra-normalization per cluster, then flatten and L2-normalize.
        vlad = F.normalize(vlad, p=2, dim=2, eps=self.eps)
        vlad = vlad.reshape(batch_size, self.clusters * channels)
        vlad = F.normalize(vlad, p=2, dim=1, eps=self.eps)
        return vlad
