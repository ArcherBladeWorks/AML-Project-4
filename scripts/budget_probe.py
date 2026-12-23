"""Measure training step cost, validation latency, and validation R@1 noise.

Intended to run once on Colab before fine-tuning experiments:
1. Benchmarks 100 training steps (after 10 warm-up steps) for every implemented
   aggregation with ``crop_layer=conv4``, ``train_from=all``, and batch sizes
   of 32 and 64 places, separating dataloader wait time from GPU compute time
   and recording peak GPU memory (catching OOM gracefully).
2. Measures validation duration across ``--val-max-places`` values (default:
   all places, 2000, and 1000).
3. Computes per-query top-1 outcomes with pre-trained ResNet18 + GAP and
   estimates validation R@1 standard deviation via bootstrap resampling without
   altering the GSV-XS split.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.split import split_places, validation_sets
from datasets.train_dataset import PlaceDataset, group_gsv_images
from datasets.transforms import AUGMENTATIONS, make_transform
from evaluation import RECALL_VALUES, extract_descriptors, find_positives
from models import AGGREGATORS, VPRModel
from utils import contrastive_loss, seed_everything


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _parse_val_max_places(raw_values: list[str]) -> list[int | None]:
    parsed: list[int | None] = []
    for item in raw_values:
        if item.lower() in {"all", "none"}:
            parsed.append(None)
        else:
            value = int(item)
            if value <= 0:
                raise ValueError(f"--val-max-places values must be positive or 'all', got {item}")
            parsed.append(value)
    return parsed


def _cycle_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def probe_training_step(
    aggregation: str,
    batch_size: int,
    places: dict[str, list[Path]],
    training_ids: list[str],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Benchmark warm-up + timed training steps for one (aggregation, batch_size)."""
    if len(training_ids) < batch_size:
        return {
            "status": "skipped",
            "reason": (
                f"Only {len(training_ids)} training places available, fewer than "
                f"batch_size={batch_size}."
            ),
        }

    try:
        model = VPRModel(
            backbone=args.backbone,
            crop_layer=args.crop_layer,
            train_from=args.train_from,
            aggregation=aggregation,
            pretrained=not args.no_pretrained,
        ).to(device)
    except NotImplementedError as exc:
        return {"status": "skipped", "reason": str(exc)}

    train_places = {pid: places[pid] for pid in training_ids}
    dataset = PlaceDataset(
        train_places,
        make_transform(args.augmentation),
        args.images_per_place,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        drop_last=True,
    )
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    data_times: list[float] = []
    compute_times: list[float] = []
    step_times: list[float] = []
    total_steps = args.warmup_steps + args.measure_steps

    try:
        iterator = _cycle_loader(loader)
        for step_idx in range(total_steps):
            t_data_start = time.perf_counter()
            images, labels = next(iterator)
            t_data_end = time.perf_counter()

            _sync(device)
            t_comp_start = time.perf_counter()
            images = images.flatten(0, 1).to(device, non_blocking=True)
            labels = labels.flatten().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                descriptors = model(images)
            loss = contrastive_loss(descriptors, labels, args.similarity_margin)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            _sync(device)
            t_comp_end = time.perf_counter()

            if step_idx >= args.warmup_steps:
                dt_data = t_data_end - t_data_start
                dt_comp = t_comp_end - t_comp_start
                data_times.append(dt_data)
                compute_times.append(dt_comp)
                step_times.append(dt_data + dt_comp)

        peak_gpu_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if device.type == "cuda"
            else None
        )
        step_arr = np.asarray(step_times, dtype=np.float64)
        data_arr = np.asarray(data_times, dtype=np.float64)
        comp_arr = np.asarray(compute_times, dtype=np.float64)
        mean_step = float(step_arr.mean())
        mean_data = float(data_arr.mean())
        mean_comp = float(comp_arr.mean())
        return {
            "status": "ok",
            "batch_size_places": int(batch_size),
            "images_per_batch": int(batch_size * args.images_per_place),
            "descriptor_dim": int(model.output_dim),
            "warmup_steps": int(args.warmup_steps),
            "measure_steps": int(args.measure_steps),
            "mean_step_s": mean_step,
            "std_step_s": float(step_arr.std(ddof=0)),
            "mean_data_wait_s": mean_data,
            "mean_compute_s": mean_comp,
            "data_wait_fraction": float(mean_data / mean_step) if mean_step > 0 else 0.0,
            "steps_per_second": float(1.0 / mean_step) if mean_step > 0 else 0.0,
            "peak_gpu_memory_mb": peak_gpu_mb,
        }
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if _is_oom(exc):
            return {
                "status": "oom",
                "batch_size_places": int(batch_size),
                "images_per_batch": int(batch_size * args.images_per_place),
                "error": str(exc),
            }
        raise
    finally:
        del model, optimizer, scaler, loader, dataset
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _per_query_hits_and_recalls(
    database_descriptors: np.ndarray,
    query_descriptors: np.ndarray,
    database_paths: list[Path],
    query_paths: list[Path],
    threshold: float,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute per-query top-1 binary outcomes and standard R@N metrics."""
    positives = find_positives(
        database_paths, query_paths, threshold, same_utm_zone=True
    )
    evaluated = np.flatnonzero([len(indices) > 0 for indices in positives])
    if len(evaluated) == 0:
        raise ValueError(
            f"None of the {len(query_paths)} validation queries has a positive within {threshold} m."
        )

    k = min(max(RECALL_VALUES), len(database_paths))
    database = torch.from_numpy(database_descriptors).to(device)
    queries = torch.from_numpy(query_descriptors[evaluated])
    hits = dict.fromkeys(RECALL_VALUES, 0)
    r1_outcomes = np.zeros(len(evaluated), dtype=np.int8)

    with torch.inference_mode():
        for start in range(0, len(queries), 256):
            query_batch = queries[start : start + 256].to(device)
            predictions = (query_batch @ database.T).topk(k, dim=1).indices.cpu().numpy()
            for offset, ranked_indices in enumerate(predictions):
                q_pos = start + offset
                correct = np.isin(ranked_indices, positives[evaluated[q_pos]])
                r1_outcomes[q_pos] = int(correct[0])
                for value in RECALL_VALUES:
                    hits[value] += int(correct[:value].any())

    metrics = {
        **{f"R@{v}": round(100.0 * hits[v] / len(evaluated), 4) for v in RECALL_VALUES},
        "queries": len(query_paths),
        "queries_evaluated": len(evaluated),
        "queries_without_positives": len(query_paths) - len(evaluated),
        "database_images": len(database_paths),
    }
    return r1_outcomes, metrics


def _bootstrap_r1_stats(
    r1_outcomes: np.ndarray,
    num_samples: int,
    seed: int,
) -> dict[str, float]:
    """Estimate validation R@1 mean, std, and 95% CI via query bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(r1_outcomes)
    # Sample indices in chunks to keep memory small even for large N.
    rates = np.empty(num_samples, dtype=np.float64)
    chunk = 200
    for start in range(0, num_samples, chunk):
        size = min(chunk, num_samples - start)
        idx = rng.integers(0, n, size=(size, n))
        rates[start : start + size] = 100.0 * r1_outcomes[idx].mean(axis=1)

    std = float(rates.std(ddof=1)) if num_samples > 1 else 0.0
    return {
        "bootstrap_samples": int(num_samples),
        "bootstrap_r1_mean": float(rates.mean()),
        "bootstrap_r1_std": std,
        "bootstrap_r1_ci95_low": float(np.percentile(rates, 2.5)),
        "bootstrap_r1_ci95_high": float(np.percentile(rates, 97.5)),
        "tie_threshold_2std": float(2.0 * std),
    }


def probe_validation_and_noise(
    places: dict[str, list[Path]],
    validation_ids: list[str],
    val_max_places_list: list[int | None],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Measure validation runtime and bootstrap R@1 noise for pre-trained GAP."""
    model = VPRModel(
        backbone=args.backbone,
        crop_layer=args.crop_layer,
        train_from="none",
        aggregation="gap",
        pretrained=not args.no_pretrained,
    ).to(device).eval()

    results: dict[str, Any] = {}
    for max_places in val_max_places_list:
        label = "all" if max_places is None else str(max_places)
        db_paths, q_paths = validation_sets(
            places, validation_ids, args.split_seed, max_places
        )
        _sync(device)
        t0 = time.perf_counter()
        descriptors = extract_descriptors(
            model,
            db_paths + q_paths,
            device,
            args.eval_batch_size,
            args.num_workers,
        )
        _sync(device)
        t_extract = time.perf_counter()
        r1_outcomes, metrics = _per_query_hits_and_recalls(
            descriptors[: len(db_paths)],
            descriptors[len(db_paths) :],
            db_paths,
            q_paths,
            args.positive_dist_threshold,
            device,
        )
        _sync(device)
        t_total = time.perf_counter()

        boot = _bootstrap_r1_stats(
            r1_outcomes,
            num_samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        results[label] = {
            "val_max_places": max_places,
            "extract_seconds": float(t_extract - t0),
            "retrieval_seconds": float(t_total - t_extract),
            "total_seconds": float(t_total - t0),
            "metrics": metrics,
            "bootstrap": boot,
            "r1_outcomes": r1_outcomes.tolist(),
        }
        print(
            f"Validation ({label}): {t_total - t0:.2f}s | "
            f"R@1={metrics['R@1']:.2f}% (bootstrap std={boot['bootstrap_r1_std']:.2f}%, "
            f"2*std={boot['tie_threshold_2std']:.2f}%, "
            f"queries={metrics['queries_evaluated']}, db={metrics['database_images']})"
        )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_workers = min(4, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(
        description="Measure Colab training step cost, validation time, and R@1 noise.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("budget_probe"))
    parser.add_argument("--backbone", choices=("resnet18", "resnet50"), default="resnet18")
    parser.add_argument("--crop-layer", choices=("conv4", "conv5"), default="conv4")
    parser.add_argument("--train-from", default="all")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--images-per-place", type=int, default=4)
    parser.add_argument("--min-images-per-place", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--positive-dist-threshold", type=float, default=25.0)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=100)
    parser.add_argument("--val-max-places", nargs="+", default=["all", "2000", "1000"])
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=default_workers)
    parser.add_argument("--augmentation", choices=AUGMENTATIONS, default="randaugment")
    parser.add_argument("--similarity-margin", type=float, default=0.5)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="skip ImageNet weights (for offline CPU tests)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    seed_everything(args.seed)
    device = torch.device(args.device)
    val_max_places_list = _parse_val_max_places(args.val_max_places)

    places = group_gsv_images(args.train_dir, args.min_images_per_place)
    split = split_places(
        places,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        threshold=args.positive_dist_threshold,
    )

    training_results: dict[str, dict[str, Any]] = {}
    for agg_name in AGGREGATORS:
        training_results[agg_name] = {}
        for bs in args.batch_sizes:
            print(f"Probing training: aggregation={agg_name}, batch_size={bs} places...")
            res = probe_training_step(
                aggregation=agg_name,
                batch_size=bs,
                places=places,
                training_ids=split.training_ids,
                device=device,
                args=args,
            )
            training_results[agg_name][f"batch_{bs}"] = res
            if res["status"] == "ok":
                print(
                    f"  ok: {res['mean_step_s']:.4f}s/step "
                    f"(data={res['mean_data_wait_s']:.4f}s [{100*res['data_wait_fraction']:.1f}%], "
                    f"compute={res['mean_compute_s']:.4f}s, "
                    f"vram={res['peak_gpu_memory_mb']} MB)"
                )
            else:
                print(f"  {res['status']}: {res.get('reason') or res.get('error')}")

    validation_results = probe_validation_and_noise(
        places=places,
        validation_ids=split.validation_ids,
        val_max_places_list=val_max_places_list,
        device=device,
        args=args,
    )

    payload = {
        "environment": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "cpu_count": os.cpu_count(),
            "num_workers": args.num_workers,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "config": {
            "backbone": args.backbone,
            "crop_layer": args.crop_layer,
            "train_from": args.train_from,
            "batch_sizes": args.batch_sizes,
            "images_per_place": args.images_per_place,
            "augmentation": args.augmentation,
            "warmup_steps": args.warmup_steps,
            "measure_steps": args.measure_steps,
            "val_max_places": val_max_places_list,
            "eval_batch_size": args.eval_batch_size,
            "bootstrap_samples": args.bootstrap_samples,
            "split_seed": args.split_seed,
            "val_fraction": args.val_fraction,
        },
        "split": {
            "hash": split.hash,
            "summary": split.summary,
        },
        "training_probe": training_results,
        "validation_probe": validation_results,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "budget.json"
    tmp_path = output_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n")
    tmp_path.replace(output_path)
    print(f"\nSaved budget probe results to {output_path}")
    return payload


if __name__ == "__main__":
    main()
