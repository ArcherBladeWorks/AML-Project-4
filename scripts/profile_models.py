"""Profile computational and memory costs of VPR models.

Measures:
- total and trainable parameter counts,
- descriptor dimensionality and float32 byte size,
- database storage requirements per test set,
- GPU/CPU extraction latency (mean and std per batch and per image, with
  warm-up and explicit CUDA synchronization),
- exact kNN top-K search latency per query against the largest database,
- peak GPU memory allocated during extraction.

Saves structured JSON output (``profile.json``) and can print Markdown or
LaTeX booktabs summary tables ready to be included in ``make_tables.py``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Reference database sizes from D1 (dataset_stats.json on full archives).
DEFAULT_DB_SIZES: dict[str, int] = {
    "sf_xs": 27191,
    "tokyo_xs": 12771,
    "svox": 17166,
}

PRESETS: dict[str, dict[str, Any]] = {
    "pretrained_gap_conv5": {
        "backbone": "resnet18",
        "crop_layer": "conv5",
        "aggregation": "avg",
        "agg_config": {},
        "train_from": "none",
    },
    "gap_conv4": {
        "backbone": "resnet18",
        "crop_layer": "conv4",
        "aggregation": "avg",
        "agg_config": {},
        "train_from": "layer3",
    },
    "gem_conv4": {
        "backbone": "resnet18",
        "crop_layer": "conv4",
        "aggregation": "gem",
        "agg_config": {},
        "train_from": "layer3",
    },
    "netvlad_conv4": {
        "backbone": "resnet18",
        "crop_layer": "conv4",
        "aggregation": "netvlad",
        "agg_config": {"clusters": 64},
        "train_from": "layer3",
    },
    "salad_conv4": {
        "backbone": "resnet18",
        "crop_layer": "conv4",
        "aggregation": "salad",
        "agg_config": {"clusters": 64, "cluster_dim": 128, "global_dim": 256},
        "train_from": "layer3",
    },
}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _count_db_images(data_root: Path) -> dict[str, int]:
    """Count database images per test set when a local data root is provided."""
    counts: dict[str, int] = {}
    candidates = {
        "sf_xs": data_root / "sf_xs" / "test" / "database",
        "tokyo_xs": data_root / "tokyo_xs" / "test" / "database",
        "svox": data_root / "svox" / "images" / "test" / "gallery",
    }
    exts = {".jpg", ".jpeg", ".png"}
    for name, folder in candidates.items():
        if folder.is_dir():
            counts[name] = sum(1 for p in folder.iterdir() if p.suffix.lower() in exts)
        else:
            counts[name] = DEFAULT_DB_SIZES[name]
    return counts


class _SimpleAVG(nn.Module):
    def __init__(self, in_channels: int, **_: Any) -> None:
        super().__init__()
        self._out_dim = int(in_channels)

    @property
    def output_dim(self) -> int:
        return self._out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(x, 1).flatten(1)


class _ProfileVPRModel(nn.Module):
    """Minimal ResNet + aggregator wrapper for standalone profiling."""

    def __init__(
        self,
        backbone_name: str,
        crop_layer: str,
        aggregator: nn.Module,
        train_from: str = "all",
    ) -> None:
        super().__init__()
        if backbone_name == "resnet18":
            net = models.resnet18(weights=None)
        elif backbone_name == "resnet50":
            net = models.resnet50(weights=None)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        stages = [
            ("stem", nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)),
            ("layer1", net.layer1),
            ("layer2", net.layer2),
            ("layer3", net.layer3),
        ]
        if crop_layer == "conv5":
            stages.append(("layer4", net.layer4))
        elif crop_layer != "conv4":
            raise ValueError(f"Unsupported crop_layer: {crop_layer}")

        self.stages = nn.ModuleDict(stages)
        self.aggregator = aggregator
        self.output_dim = int(aggregator.output_dim)
        self._apply_train_from(train_from)

    def _apply_train_from(self, train_from: str) -> None:
        order = list(self.stages.keys())
        if train_from in {"none", "frozen"}:
            for p in self.stages.parameters():
                p.requires_grad_(False)
        elif train_from in {"all", "full"}:
            for p in self.stages.parameters():
                p.requires_grad_(True)
        elif train_from in order:
            start_idx = order.index(train_from)
            for idx, name in enumerate(order):
                requires_grad = idx >= start_idx
                for p in self.stages[name].parameters():
                    p.requires_grad_(requires_grad)
        else:
            raise ValueError(f"Unsupported train_from value: {train_from}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for stage in self.stages.values():
            x = stage(x)
        desc = self.aggregator(x)
        return F.normalize(desc, p=2, dim=1)


def _channels_for(backbone_name: str, crop_layer: str) -> int:
    if backbone_name == "resnet18":
        return 256 if crop_layer == "conv4" else 512
    if backbone_name == "resnet50":
        return 1024 if crop_layer == "conv4" else 2048
    raise ValueError(f"Unsupported backbone: {backbone_name}")


def _build_aggregator(aggregation: str, in_channels: int, agg_config: dict[str, Any]) -> nn.Module:
    key = "avg" if aggregation == "gap" else aggregation.lower()

    # Prefer the shared registry once it exists on main.
    try:
        agg_pkg = importlib.import_module("models.aggregators")
        registry = getattr(agg_pkg, "AGGREGATORS", None)
        if registry and key in registry:
            return registry[key](in_channels=in_channels, **agg_config)
    except ImportError:
        pass

    if key == "avg":
        return _SimpleAVG(in_channels=in_channels)

    fallback_specs = {
        "netvlad": ("models.aggregators.netvlad", "NetVLAD"),
        "gem": ("models.aggregators.gem", "GeM"),
        "salad": ("models.aggregators.salad", "SALAD"),
    }
    if key in fallback_specs:
        module_name, class_name = fallback_specs[key]
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise ImportError(
                f"Aggregator '{aggregation}' is not available on this branch yet "
                f"(missing {module_name})."
            ) from exc
        return getattr(module, class_name)(in_channels=in_channels, **agg_config)

    raise ValueError(f"Unsupported or unavailable aggregation: {aggregation}")


def _build_model_from_config(
    name: str,
    backbone: str,
    crop_layer: str,
    aggregation: str,
    agg_config: dict[str, Any],
    train_from: str,
) -> tuple[str, nn.Module]:
    in_channels = _channels_for(backbone, crop_layer)
    aggregator = _build_aggregator(aggregation, in_channels, agg_config)
    model = _ProfileVPRModel(backbone, crop_layer, aggregator, train_from=train_from)
    return name, model


def _load_model_from_checkpoint(path: Path) -> tuple[str, nn.Module, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model_cfg = ckpt.get("model_config") or {}
    backbone = model_cfg.get("backbone", ckpt.get("backbone", "resnet18"))
    crop_layer = model_cfg.get("crop_layer", ckpt.get("crop_layer", "conv4"))
    aggregation = model_cfg.get("aggregation", ckpt.get("aggregation", "gem"))
    agg_config = model_cfg.get("agg_config", ckpt.get("agg_config", {})) or {}
    train_from = model_cfg.get(
        "train_from",
        ckpt.get("train_from", ckpt.get("backbone_training", "full")),
    )

    name = path.parent.name if path.parent.name else path.stem
    _, model = _build_model_from_config(
        name=name,
        backbone=backbone,
        crop_layer=crop_layer,
        aggregation=aggregation,
        agg_config=agg_config,
        train_from=train_from,
    )
    meta = {
        "checkpoint": str(path),
        "backbone": backbone,
        "crop_layer": crop_layer,
        "aggregation": aggregation,
        "agg_config": agg_config,
        "train_from": train_from,
        "training_split_hash": ckpt.get("training_split_hash"),
    }
    return name, model, meta


@torch.no_grad()
def _measure_extraction_latency(
    model: nn.Module,
    batch_size: int,
    image_size: int,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    inputs = torch.randn(batch_size, 3, image_size, image_size, device=device)

    for _ in range(warmup):
        _ = model(inputs)
    _sync(device)

    times_ms: list[float] = []
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        _ = model(inputs)
        _sync(device)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    per_image = arr / float(batch_size)
    return {
        "batch_size": int(batch_size),
        "warmup": int(warmup),
        "repeats": int(repeats),
        "mean_batch_ms": float(arr.mean()),
        "std_batch_ms": float(arr.std(ddof=0)),
        "mean_per_image_ms": float(per_image.mean()),
        "std_per_image_ms": float(per_image.std(ddof=0)),
    }


@torch.no_grad()
def _measure_knn_latency(
    descriptor_dim: int,
    db_size: int,
    k: int,
    num_queries: int,
    device: torch.device,
    warmup: int = 3,
) -> dict[str, Any]:
    # L2-normalized descriptors: cosine similarity top-K is equivalent to L2 top-K.
    db = F.normalize(torch.randn(db_size, descriptor_dim, device=device), p=2, dim=1)
    queries = F.normalize(torch.randn(num_queries, descriptor_dim, device=device), p=2, dim=1)
    k_eff = min(k, db_size)

    for i in range(min(warmup, num_queries)):
        sims = db @ queries[i]
        _ = torch.topk(sims, k=k_eff)
    _sync(device)

    times_ms: list[float] = []
    for i in range(num_queries):
        q = queries[i]
        _sync(device)
        t0 = time.perf_counter()
        sims = db @ q
        _ = torch.topk(sims, k=k_eff)
        _sync(device)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "db_size": int(db_size),
        "k": int(k_eff),
        "num_queries": int(num_queries),
        "mean_per_query_ms": float(arr.mean()),
        "std_per_query_ms": float(arr.std(ddof=0)),
    }


def profile_model(
    name: str,
    model: nn.Module,
    meta: dict[str, Any],
    db_sizes: dict[str, int],
    device: torch.device,
    batch_sizes: list[int],
    image_size: int = 224,
    warmup: int = 5,
    repeats: int = 20,
    knn_queries: int = 100,
    knn_k: int = 20,
) -> dict[str, Any]:
    model = model.to(device).eval()

    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    with torch.no_grad():
        sample = torch.randn(1, 3, image_size, image_size, device=device)
        descriptor_dim = int(model(sample).shape[1])

    bytes_per_desc = descriptor_dim * 4  # float32
    db_memory = {
        ds_name: {
            "num_images": int(count),
            "bytes": int(count * bytes_per_desc),
            "mb": float(count * bytes_per_desc / (1024 ** 2)),
        }
        for ds_name, count in db_sizes.items()
    }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    extraction: dict[str, Any] = {}
    for bs in batch_sizes:
        extraction[f"batch_{bs}"] = _measure_extraction_latency(
            model=model,
            batch_size=bs,
            image_size=image_size,
            device=device,
            warmup=warmup,
            repeats=repeats,
        )

    peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else None
    )

    largest_db_name, largest_db_size = max(db_sizes.items(), key=lambda kv: kv[1])
    knn = _measure_knn_latency(
        descriptor_dim=descriptor_dim,
        db_size=largest_db_size,
        k=knn_k,
        num_queries=knn_queries,
        device=device,
    )
    knn["largest_db"] = largest_db_name

    return {
        "name": name,
        "meta": meta,
        "environment": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "input_resolution": f"{image_size}x{image_size}",
        },
        "total_params": total_params,
        "trainable_params": trainable_params,
        "descriptor_dim": descriptor_dim,
        "bytes_per_descriptor_fp32": bytes_per_desc,
        "database_memory": db_memory,
        "extraction_latency": extraction,
        "knn_search_latency": knn,
        "peak_gpu_memory_mb": peak_gpu_mb,
    }


def format_cost_table_markdown(profiles: list[dict[str, Any]]) -> str:
    """Format a Markdown table of model costs suitable for docs/RESULTS.md."""
    headers = [
        "Model",
        "Total Params",
        "Trainable",
        "Dim",
        "Bytes/Desc",
        "SF-XS DB (MB)",
        "Tokyo-XS DB (MB)",
        "SVOX DB (MB)",
        "Extract b=1 (ms/img)",
        "Extract b=64 (ms/img)",
        "kNN (ms/query)",
        "Peak VRAM (MB)",
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]

    for p in profiles:
        db = p["database_memory"]
        ext = p["extraction_latency"]
        b1 = ext.get("batch_1")
        b64 = ext.get("batch_64")
        b1_s = f"{b1['mean_per_image_ms']:.2f} ± {b1['std_per_image_ms']:.2f}" if b1 else "-"
        b64_s = f"{b64['mean_per_image_ms']:.2f} ± {b64['std_per_image_ms']:.2f}" if b64 else "-"
        knn = p["knn_search_latency"]
        knn_s = f"{knn['mean_per_query_ms']:.3f} ± {knn['std_per_query_ms']:.3f}"
        vram_s = f"{p['peak_gpu_memory_mb']:.1f}" if p["peak_gpu_memory_mb"] is not None else "-"
        row = [
            p["name"],
            f"{p['total_params']:,}",
            f"{p['trainable_params']:,}",
            str(p["descriptor_dim"]),
            str(p["bytes_per_descriptor_fp32"]),
            f"{db['sf_xs']['mb']:.1f}" if "sf_xs" in db else "-",
            f"{db['tokyo_xs']['mb']:.1f}" if "tokyo_xs" in db else "-",
            f"{db['svox']['mb']:.1f}" if "svox" in db else "-",
            b1_s,
            b64_s,
            knn_s,
            vram_s,
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def format_cost_table_latex(profiles: list[dict[str, Any]]) -> str:
    """Format a LaTeX booktabs cost table for the report."""
    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Model & Params & Trainable & Dim & SF-XS DB (MB) & b=1 (ms) & b=64 (ms) & kNN (ms) & VRAM (MB) \\",
        r"\midrule",
    ]
    for p in profiles:
        db = p["database_memory"]
        ext = p["extraction_latency"]
        b1 = ext.get("batch_1")
        b64 = ext.get("batch_64")
        b1_s = f"{b1['mean_per_image_ms']:.2f}" if b1 else "-"
        b64_s = f"{b64['mean_per_image_ms']:.2f}" if b64 else "-"
        knn_s = f"{p['knn_search_latency']['mean_per_query_ms']:.3f}"
        vram_s = f"{p['peak_gpu_memory_mb']:.1f}" if p["peak_gpu_memory_mb"] is not None else "-"
        sf_mb = f"{db['sf_xs']['mb']:.1f}" if "sf_xs" in db else "-"
        name = p["name"].replace("_", r"\_")
        lines.append(
            f"{name} & {p['total_params'] / 1e6:.2f}M & {p['trainable_params'] / 1e6:.2f}M & "
            f"{p['descriptor_dim']} & {sf_mb} & {b1_s} & {b64_s} & {knn_s} & {vram_s} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile VPR model parameters, descriptor memory, and latency.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        nargs="*",
        default=[],
        help="built-in model configurations to profile without a checkpoint",
    )
    parser.add_argument("--name", type=str, default=None, help="label for a single custom config")
    parser.add_argument("--backbone", choices=("resnet18", "resnet50"), default=None)
    parser.add_argument("--crop-layer", choices=("conv4", "conv5"), default="conv4")
    parser.add_argument("--aggregation", type=str, default=None)
    parser.add_argument("--agg-config", type=str, default="{}")
    parser.add_argument("--train-from", type=str, default="layer3")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 64])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--knn-queries", type=int, default=100)
    parser.add_argument("--knn-k", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("profile.json"))
    parser.add_argument("--latex-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    args = parse_args(argv)
    device = torch.device(args.device)
    db_sizes = _count_db_images(args.data_root) if args.data_root else dict(DEFAULT_DB_SIZES)

    targets: list[tuple[str, nn.Module, dict[str, Any]]] = []
    for ckpt_path in args.checkpoint:
        targets.append(_load_model_from_checkpoint(ckpt_path))

    for preset_name in args.preset:
        cfg = PRESETS[preset_name]
        name, model = _build_model_from_config(
            name=preset_name,
            backbone=cfg["backbone"],
            crop_layer=cfg["crop_layer"],
            aggregation=cfg["aggregation"],
            agg_config=cfg["agg_config"],
            train_from=cfg["train_from"],
        )
        targets.append((name, model, {"preset": preset_name, **cfg}))

    if args.backbone and args.aggregation:
        agg_config = json.loads(args.agg_config)
        label = args.name or f"{args.backbone}_{args.aggregation}_{args.crop_layer}"
        name, model = _build_model_from_config(
            name=label,
            backbone=args.backbone,
            crop_layer=args.crop_layer,
            aggregation=args.aggregation,
            agg_config=agg_config,
            train_from=args.train_from,
        )
        targets.append(
            (
                name,
                model,
                {
                    "backbone": args.backbone,
                    "crop_layer": args.crop_layer,
                    "aggregation": args.aggregation,
                    "agg_config": agg_config,
                    "train_from": args.train_from,
                },
            )
        )

    if not targets:
        raise ValueError("Provide at least one --checkpoint, --preset, or --backbone/--aggregation.")

    profiles: list[dict[str, Any]] = []
    for name, model, meta in targets:
        print(f"Profiling {name} on {device}...")
        profiles.append(
            profile_model(
                name=name,
                model=model,
                meta=meta,
                db_sizes=db_sizes,
                device=device,
                batch_sizes=args.batch_sizes,
                image_size=args.image_size,
                warmup=args.warmup,
                repeats=args.repeats,
                knn_queries=args.knn_queries,
                knn_k=args.knn_k,
            )
        )

    payload = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "models": profiles,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved profiling results to {args.output}\n")
    print(format_cost_table_markdown(profiles))

    if args.latex_out is not None:
        args.latex_out.parent.mkdir(parents=True, exist_ok=True)
        args.latex_out.write_text(format_cost_table_latex(profiles) + "\n")
        print(f"\nSaved LaTeX cost table to {args.latex_out}")

    return profiles


if __name__ == "__main__":
    main()
