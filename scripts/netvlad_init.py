"""Compute and cache NetVLAD k-means centroids from the GSV-XS training split.

Only images belonging to the training split are read; validation and test
images are never touched. The cache filename encodes a SHA-256 key over the
split hash and clustering configuration so repeated runs reuse the cached file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.train_dataset import group_gsv_images
from datasets.transforms import make_transform
from models.aggregators.netvlad import NetVLAD


class _ImageListDataset(Dataset):
    def __init__(self, paths: list[Path], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def _compute_training_split(
    train_dir: Path,
    min_images_per_place: int,
    val_fraction: float,
    seed: int,
) -> tuple[list[Path], str]:
    """Reproduce the place-disjoint GSV-XS split used in training.py."""
    places = group_gsv_images(train_dir, min_images_per_place)
    all_ids = sorted(places)
    if len(all_ids) < 2:
        raise ValueError("GSV-XS must contain at least two eligible places.")

    rng = np.random.default_rng(seed)
    shuffled_ids = rng.permutation(all_ids)
    val_count = max(1, round(len(all_ids) * val_fraction))
    if val_count >= len(all_ids):
        raise ValueError("The validation split leaves no training places.")

    validation_ids = sorted(shuffled_ids[:val_count].tolist())
    training_ids = sorted(shuffled_ids[val_count:].tolist())
    split_payload = json.dumps(
        {"train": training_ids, "validation": validation_ids},
        separators=(",", ":"),
    )
    split_hash = hashlib.sha256(split_payload.encode()).hexdigest()

    train_images: list[Path] = []
    for place_id in training_ids:
        train_images.extend(places[place_id])
    return train_images, split_hash


def _build_truncated_backbone(
    backbone_name: str,
    crop_layer: str,
    pretrained: bool = True,
) -> tuple[torch.nn.Module, int]:
    """Return a frozen ResNet feature extractor truncated at conv4 or conv5."""
    if backbone_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        channels = 256 if crop_layer == "conv4" else 512
    elif backbone_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = models.resnet50(weights=weights)
        channels = 1024 if crop_layer == "conv4" else 2048
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    layers = [net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3]
    if crop_layer == "conv5":
        layers.append(net.layer4)
    elif crop_layer != "conv4":
        raise ValueError(f"Unsupported crop layer: {crop_layer}")

    extractor = torch.nn.Sequential(*layers)
    extractor.eval()
    for param in extractor.parameters():
        param.requires_grad_(False)
    return extractor, channels


def _cache_key(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


@torch.no_grad()
def extract_descriptors(
    extractor: torch.nn.Module,
    image_paths: list[Path],
    num_descriptors: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    seed: int,
) -> np.ndarray:
    """Extract a random subsample of local spatial descriptors from images."""
    dataset = _ImageListDataset(image_paths, make_transform(training=False))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    # Distribute the descriptor budget evenly across images.
    per_image_cap = max(1, int(np.ceil(num_descriptors / max(1, len(image_paths)))))

    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        feat_map = extractor(batch)  # [B, C, H, W]
        bsz, channels, height, width = feat_map.shape
        spatial = feat_map.permute(0, 2, 3, 1).reshape(bsz, height * width, channels)
        spatial_np = spatial.float().cpu().numpy()
        for i in range(bsz):
            hw = spatial_np.shape[1]
            if hw > per_image_cap:
                idx = rng.choice(hw, size=per_image_cap, replace=False)
                chunks.append(spatial_np[i, idx])
            else:
                chunks.append(spatial_np[i])

    descriptors = np.concatenate(chunks, axis=0)
    if descriptors.shape[0] > num_descriptors:
        idx = rng.choice(descriptors.shape[0], size=num_descriptors, replace=False)
        descriptors = descriptors[idx]
    return descriptors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute and cache NetVLAD centroids from GSV-XS training images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--backbone", choices=("resnet18", "resnet50"), default="resnet18")
    parser.add_argument("--crop-layer", choices=("conv4", "conv5"), default="conv4")
    parser.add_argument("--clusters", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=None, help="fixed alpha; omit to estimate from data")
    parser.add_argument("--num-images", type=int, default=5000)
    parser.add_argument("--num-descriptors", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--min-images-per-place", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-normalize-input", action="store_true")
    parser.add_argument("--niter", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights (for offline tests)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    train_images, split_hash = _compute_training_split(
        args.train_dir,
        min_images_per_place=args.min_images_per_place,
        val_fraction=args.val_fraction,
        seed=args.split_seed,
    )
    normalize_input = not args.no_normalize_input
    key_payload = {
        "training_split_hash": split_hash,
        "backbone": args.backbone,
        "crop_layer": args.crop_layer,
        "clusters": args.clusters,
        "alpha": args.alpha,
        "num_images": args.num_images,
        "num_descriptors": args.num_descriptors,
        "normalize_input": normalize_input,
        "seed": args.seed,
        "niter": args.niter,
    }
    key = _cache_key(key_payload)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.cache_dir / f"netvlad_centroids_{key}.pt"

    if output_path.is_file() and not args.overwrite:
        print(f"Using cached NetVLAD centroids: {output_path}")
        return output_path

    py_rng = random.Random(args.seed)
    sampled_images = list(train_images)
    py_rng.shuffle(sampled_images)
    sampled_images = sampled_images[: min(args.num_images, len(sampled_images))]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor, in_channels = _build_truncated_backbone(
        args.backbone,
        args.crop_layer,
        pretrained=not args.no_pretrained,
    )
    extractor = extractor.to(device)

    print(
        f"Extracting up to {args.num_descriptors} local descriptors from "
        f"{len(sampled_images)} training images ({args.backbone}/{args.crop_layer}, "
        f"device={device})..."
    )
    descriptors = extract_descriptors(
        extractor=extractor,
        image_paths=sampled_images,
        num_descriptors=args.num_descriptors,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        seed=args.seed,
    )
    print(f"Running k-means for {args.clusters} clusters on shape {descriptors.shape}...")
    aggregator = NetVLAD(
        in_channels=in_channels,
        clusters=args.clusters,
        alpha=args.alpha,
        normalize_input=normalize_input,
    )
    info = aggregator.init_from_features(descriptors, seed=args.seed, niter=args.niter)

    payload = {
        "centroids": aggregator.centroids.detach().cpu(),
        "alpha": float(info["alpha"]),
        "backend": info["backend"],
        "cache_key": key,
        "config": key_payload,
        "num_sampled_images": len(sampled_images),
        "num_descriptors_used": info["num_features"],
    }
    tmp_path = output_path.with_suffix(".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(output_path)
    print(
        f"Saved NetVLAD centroids to {output_path} "
        f"(backend={info['backend']}, alpha={info['alpha']:.4f}, "
        f"shape={tuple(payload['centroids'].shape)})."
    )
    return output_path


if __name__ == "__main__":
    main()
