"""GSV-XS training loop with resumable checkpoints."""

import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.split import print_split, split_places
from datasets.test_dataset import PathDataset
from datasets.train_dataset import PlaceDataset, group_gsv_images
from datasets.transforms import make_transform
from evaluation import RECALL_VALUES, evaluate_validation, format_metrics
from models import VPRModel
from utils import (
    contrastive_loss,
    load_checkpoint,
    pair_statistics,
    restore_rng_state,
    rng_state,
    save_checkpoint,
    summarize_pairs,
    write_json,
)

# Settings that change the trained weights or the selection of the best epoch.
# A run can only be resumed with the same values.
TRAINING_SETTINGS = (
    "seed",
    "split_seed",
    "val_fraction",
    "val_max_places",
    "min_images_per_place",
    "positive_dist_threshold",
    "batch_size",
    "images_per_place",
    "steps_per_epoch",
    "augmentation",
    "optimizer",
    "lr_backbone",
    "lr_head",
    "weight_decay",
    "scheduler",
    "warmup_steps",
    "similarity_margin",
)
INIT_IMAGES = 1000
INIT_FEATURES_PER_IMAGE = 50


def load_places(args):
    """Return the eligible places and their spatial split."""
    all_places = group_gsv_images(args.train_dir, min_images_per_place=1)
    places = {
        place_id: paths
        for place_id, paths in all_places.items()
        if len(paths) >= args.min_images_per_place
    }
    discarded_images = sum(map(len, all_places.values())) - sum(map(len, places.values()))
    print(
        f"GSV-XS: {len(places)} places with at least {args.min_images_per_place} images; "
        f"{len(all_places) - len(places)} places ({discarded_images} images) discarded"
    )
    if len(places) < 2:
        raise ValueError("GSV-XS must contain at least two eligible places.")
    split = split_places(
        places, args.val_fraction, args.split_seed, args.positive_dist_threshold
    )
    split.summary["discarded_places"] = len(all_places) - len(places)
    split.summary["discarded_images"] = discarded_images
    print_split(split)
    if len(split.training_ids) < args.batch_size:
        raise ValueError(
            f"Only {len(split.training_ids)} training places are available, fewer than "
            f"--batch-size={args.batch_size}."
        )
    return places, split


def build_optimizer(model, args):
    """Create one parameter group for the backbone and one for the aggregation layer."""
    groups = []
    for name, module, learning_rate in (
        ("backbone", model.backbone, args.lr_backbone),
        ("head", model.aggregator, args.lr_head),
    ):
        parameters = [p for p in module.parameters() if p.requires_grad]
        if parameters:
            groups.append({"params": parameters, "lr": learning_rate, "name": name})
    if not groups:
        raise ValueError(
            f"Nothing to train: --train-from {args.train_from} freezes the backbone and "
            f"the {args.aggregation} aggregation has no parameters."
        )
    if args.optimizer == "sgd":
        return torch.optim.SGD(groups, momentum=0.9, weight_decay=args.weight_decay)
    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[args.optimizer]
    return optimizer_class(groups, weight_decay=args.weight_decay)


def build_scheduler(optimizer, args, total_steps):
    """Return a per-step cosine decay to zero with linear warmup, or ``None``."""
    if args.scheduler == "none":
        return None
    warmup = args.warmup_steps
    if warmup >= total_steps:
        raise ValueError(f"--warmup-steps {warmup} must be lower than the {total_steps} total steps.")

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total_steps - warmup)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def initialize_aggregator(model, places, training_ids, device, args):
    """Give local features of training images to aggregators that need them."""
    init_from_features = getattr(model.aggregator, "init_from_features", None)
    if init_from_features is None:
        return
    rng = np.random.default_rng(args.seed)
    paths = [path for place_id in training_ids for path in places[place_id]]
    chosen = rng.choice(len(paths), size=min(INIT_IMAGES, len(paths)), replace=False)
    loader = DataLoader(
        PathDataset([paths[index] for index in chosen], make_transform()),
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
    )
    samples = []
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            for features in model.backbone(images.to(device)).flatten(2).transpose(1, 2).cpu():
                count = min(INIT_FEATURES_PER_IMAGE, len(features))
                kept = rng.choice(len(features), size=count, replace=False)
                samples.append(features[torch.from_numpy(kept)])
        samples = torch.cat(samples)
        print(f"Initializing {args.aggregation} from {len(samples)} local features")
        init_from_features(samples)


def check_resume(checkpoint, model_config, training_config):
    """Raise an error that lists every setting that differs from the checkpoint."""
    saved = {**checkpoint["model_config"], **checkpoint["training_config"]}
    current = {**model_config, **training_config}
    names = [*model_config, *TRAINING_SETTINGS]
    if training_config["scheduler"] != "none":
        # The learning rate of every step depends on the total number of epochs.
        names.append("epochs")
    differences = [
        f"  --{name.replace('_', '-')}: checkpoint {saved[name]}, command line {current[name]}"
        for name in names
        if saved[name] != current[name]
    ]
    if differences:
        raise ValueError(
            "The run cannot be resumed with different settings:\n" + "\n".join(differences)
        )
    if saved["num_workers"] != current["num_workers"]:
        print(
            f"Note: --num-workers changed from {saved['num_workers']} to "
            f"{current['num_workers']}; the random augmentations will differ from those "
            "of an uninterrupted run."
        )


def train_epoch(model, loader, optimizer, scheduler, scaler, device, args):
    """Run one epoch and return its loss, pair similarities, speed and learning rates."""
    model.train()
    loss_total, pair_totals, steps = 0.0, 0.0, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for images, labels in loader:
        images = images.flatten(0, 1).to(device, non_blocking=True)
        labels = labels.flatten().to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            descriptors = model(images)
        # The model returns float32 descriptors; the loss stays out of autocast.
        loss = contrastive_loss(descriptors, labels, args.similarity_margin)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        learning_rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
        if scheduler is not None:
            scheduler.step()
        pair_totals += pair_statistics(descriptors, labels, args.similarity_margin)
        loss_total += loss.item()
        steps += 1
        if steps >= args.steps_per_epoch:
            break
    seconds = time.perf_counter() - start
    return {
        "mean_train_loss": loss_total / steps,
        "training_pairs": summarize_pairs(pair_totals),
        "steps": steps,
        "learning_rates": learning_rates,
        "train_seconds": round(seconds, 2),
        "steps_per_second": round(steps / seconds, 3),
    }


def train(args, device):
    # Built first: an invalid configuration fails before the dataset is read.
    model = VPRModel(
        args.backbone,
        args.crop_layer,
        args.train_from,
        args.aggregation,
        args.agg_config,
        pretrained=args.resume is None,
    ).to(device)
    optimizer = build_optimizer(model, args)
    training_config = {
        name: getattr(args, name) for name in (*TRAINING_SETTINGS, "epochs", "num_workers")
    }
    checkpoint = None
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        check_resume(checkpoint, model.config, training_config)
    elif (args.output_dir / "last.pt").exists():
        raise FileExistsError(
            f"{args.output_dir} already contains a run: use --resume "
            f"{args.output_dir / 'last.pt'} to continue it, or another --output-dir."
        )

    places, split = load_places(args)
    if checkpoint is not None and checkpoint["training_split_hash"] != split.hash:
        raise ValueError(
            "The GSV-XS split differs from the one of the checkpoint although the settings "
            "are the same: the training images are not the same."
        )
    loader = DataLoader(
        PlaceDataset(
            {place_id: places[place_id] for place_id in split.training_ids},
            make_transform(args.augmentation),
            args.images_per_place,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    steps_per_epoch = min(args.steps_per_epoch, len(loader))
    if steps_per_epoch < args.steps_per_epoch:
        print(
            f"The training places fill {len(loader)} batches: epochs have {steps_per_epoch} "
            f"steps instead of --steps-per-epoch {args.steps_per_epoch}."
        )
    scheduler = build_scheduler(optimizer, args, args.epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history, best, start_epoch = [], None, 1
    if checkpoint is None:
        initialize_aggregator(model, places, split.training_ids, device, args)
    else:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if checkpoint["scaler_state_dict"]:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        history, best = checkpoint["history"], checkpoint["best"]
        start_epoch = checkpoint["epoch"] + 1
        restore_rng_state(checkpoint["rng_state"])
        print(f"Resuming from {args.resume}: {checkpoint['epoch']} epochs completed")
        if start_epoch > args.epochs:
            print(f"Nothing to do: --epochs is {args.epochs}.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    def write_history():
        write_json(
            args.output_dir / "training_history.json",
            {
                "model_config": model.config,
                "descriptor_dim": model.output_dim,
                "training_config": training_config,
                "training_split_hash": split.hash,
                "split": split.summary,
                "best": best,
                "history": history,
            },
        )

    # The checkpoint is the reference: entries of the JSON file that are newer
    # than the resumed epoch are dropped here.
    write_history()

    for epoch in range(start_epoch, args.epochs + 1):
        entry = {"epoch": epoch}
        entry.update(train_epoch(model, loader, optimizer, scheduler, scaler, device, args))
        # Read before the validation, whose images also go through the layer.
        aggregator_stats = model.aggregator.epoch_stats()
        if aggregator_stats:
            entry["aggregator_stats"] = {k: float(v) for k, v in aggregator_stats.items()}
        validation_start = time.perf_counter()
        metrics = evaluate_validation(model, places, split.validation_ids, device, args)
        entry["validation_seconds"] = round(time.perf_counter() - validation_start, 2)
        entry["seconds"] = round(entry["train_seconds"] + entry["validation_seconds"], 2)
        entry["peak_gpu_memory_mb"] = (
            round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if device.type == "cuda"
            else None
        )
        entry["validation"] = metrics
        history.append(entry)

        # Hits are compared instead of rounded percentages; R@5 breaks ties on
        # R@1, and the earlier epoch is kept when both are equal.
        score = [metrics["hits"]["R@1"], metrics["hits"]["R@5"]]
        improved = best is None or score > best["hits"]
        if improved:
            best = {
                "epoch": epoch,
                "hits": score,
                **{f"R@{value}": metrics[f"R@{value}"] for value in RECALL_VALUES},
            }
        rates = ", ".join(f"{k}={v:.3g}" for k, v in entry["learning_rates"].items())
        print(
            f"Epoch {epoch}/{args.epochs}: loss={entry['mean_train_loss']:.4f}, "
            f"{entry['steps']} steps, {entry['steps_per_second']:.2f} steps/s, "
            f"train {entry['train_seconds']:.0f} s, "
            f"validation {entry['validation_seconds']:.0f} s, lr {rates}, "
            f"peak GPU memory {entry['peak_gpu_memory_mb']} MB"
        )
        print("Training pairs: " + ", ".join(f"{k}={v}" for k, v in entry["training_pairs"].items()))
        if aggregator_stats:
            print("Aggregator: " + ", ".join(f"{k}={v:.4g}" for k, v in aggregator_stats.items()))
        print(f"Validation: {format_metrics(metrics)}{' [best]' if improved else ''}")

        state = {
            "model_config": model.config,
            "training_config": training_config,
            "training_split_hash": split.hash,
            "split": split.summary,
            "epoch": epoch,
            "best": best,
            "history": history,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": rng_state(),
        }
        # best.pt first: if the runtime stops between the two writes, the epoch
        # is repeated from last.pt and best.pt is written again.
        if improved:
            save_checkpoint(args.output_dir / "best.pt", state)
        save_checkpoint(args.output_dir / "last.pt", state)
        write_history()
