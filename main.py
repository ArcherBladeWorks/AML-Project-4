"""Main command-line entry point for the VPR project experiments."""

import hashlib
import json

import torch

from evaluation import evaluate_benchmarks
from models import VPRModel
from parser import parse_args
from training import train
from utils import load_checkpoint, seed_everything, write_json


def _validate_args(args):
    if args.num_workers < 0 or args.eval_batch_size < 1:
        raise ValueError("Worker count must be non-negative and evaluation batch size positive.")
    if args.positive_dist_threshold < 0:
        raise ValueError("--positive-dist-threshold must be non-negative.")
    if args.mode == "evaluate":
        if args.resume is not None:
            raise ValueError("--resume is only valid with --mode train.")
        if (args.checkpoint is None) == (args.eval_pretrained == "none"):
            raise ValueError(
                "Evaluation needs either --checkpoint or --eval-pretrained {conv4,conv5,both}."
            )
        return

    if args.checkpoint is not None or args.eval_pretrained != "none":
        raise ValueError(
            "--checkpoint and --eval-pretrained are for evaluation; use --resume when training."
        )
    if args.resume is not None and args.resume.resolve().parent != args.output_dir.resolve():
        raise ValueError("--resume must point to a checkpoint inside --output-dir.")
    if args.epochs < 1 or args.steps_per_epoch < 1 or args.batch_size < 1:
        raise ValueError("Epochs, steps per epoch, and batch size must be positive.")
    if args.images_per_place < 2:
        raise ValueError("--images-per-place must be at least two.")
    if args.min_images_per_place < args.images_per_place:
        raise ValueError("--min-images-per-place must be at least --images-per-place.")
    if not -1.0 <= args.similarity_margin <= 1.0:
        raise ValueError("--similarity-margin must be between -1 and 1.")
    if args.lr_backbone <= 0 or args.lr_head <= 0 or args.weight_decay < 0:
        raise ValueError("Learning rates must be positive and weight decay non-negative.")
    if args.warmup_steps < 0 or (args.warmup_steps > 0 and args.scheduler == "none"):
        raise ValueError("--warmup-steps must be non-negative and requires --scheduler cosine.")
    if not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between zero and one.")
    if args.val_max_places is not None and args.val_max_places < 1:
        raise ValueError("--val-max-places must be positive.")


def _evaluate(model, source, output_dir, device, args):
    """Evaluate one model, updating ``results.json`` after each test set."""
    description = {
        "source": source,
        "model_config": model.config,
        "descriptor_dim": model.output_dim,
        "positive_distance_threshold_m": args.positive_dist_threshold,
    }
    path = output_dir / "results.json"
    results = json.loads(path.read_text()) if path.is_file() else {}
    # Test sets evaluated earlier are kept only if they refer to the same weights.
    same_model = all(results.get(key) == value for key, value in description.items())
    datasets = results["datasets"] if same_model else {}
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nEvaluating {model.config}: {model.output_dim}-d descriptors")
    for name, metrics in evaluate_benchmarks(
        model, args.data_root, args.eval_datasets, device, args
    ):
        datasets[name] = metrics
        write_json(path, {**description, "datasets": datasets})
    print(f"Saved metrics to {path}")


def evaluate_checkpoint(args, device):
    checkpoint = load_checkpoint(args.checkpoint)
    model = VPRModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    source = {
        "checkpoint": args.checkpoint.name,
        "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "epoch": checkpoint["epoch"],
        "training_split_hash": checkpoint["training_split_hash"],
    }
    _evaluate(model, source, args.output_dir, device, args)


def evaluate_pretrained(args, device):
    """Evaluate ImageNet ResNet18 + GAP without fine-tuning.

    ``conv5`` pools the final convolutional feature map of the network (512-d);
    ``conv4`` uses the same crop as the default training configuration (256-d).
    """
    crops = ("conv4", "conv5") if args.eval_pretrained == "both" else (args.eval_pretrained,)
    for crop_layer in crops:
        model = VPRModel("resnet18", crop_layer, "none", "gap", pretrained=True).to(device)
        source = {"checkpoint": None, "weights": "ImageNet, no fine-tuning"}
        _evaluate(model, source, args.output_dir / f"gap_{crop_layer}", device, args)


def main(argv=None):
    args = parse_args(argv)
    _validate_args(args)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; input resolution: 224x224")
    if args.mode == "train":
        train(args, device)
    elif args.checkpoint is not None:
        evaluate_checkpoint(args, device)
    else:
        evaluate_pretrained(args, device)


if __name__ == "__main__":
    main()
