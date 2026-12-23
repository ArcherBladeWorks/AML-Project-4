"""Command-line arguments for training and evaluating VPR models."""

import argparse
import json
import os
from pathlib import Path

from datasets.test_dataset import BENCHMARKS
from datasets.transforms import AUGMENTATIONS
from models.aggregators import AGGREGATORS
from models.backbone import BACKBONES, CROP_LAYERS, TRAIN_FROM


def _json_object(text):
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("expected a JSON object, e.g. '{\"p\": 3}'")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train or evaluate visual place recognition models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("evaluate", "train"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/run"))
    parser.add_argument("--positive-dist-threshold", type=float, default=25.0)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1))

    model = parser.add_argument_group("model (training only; evaluation reads the checkpoint)")
    model.add_argument("--backbone", choices=BACKBONES, default="resnet18")
    model.add_argument(
        "--crop-layer",
        choices=tuple(CROP_LAYERS),
        default="conv4",
        help="last stage kept: conv4 is torchvision layer3, conv5 is layer4",
    )
    model.add_argument(
        "--train-from",
        choices=TRAIN_FROM,
        default="all",
        help="first trained stage, the previous ones are frozen; none freezes the backbone",
    )
    model.add_argument("--aggregation", choices=tuple(AGGREGATORS), default="gap")
    model.add_argument(
        "--agg-config",
        type=_json_object,
        default={},
        help="aggregation hyperparameters as a JSON object",
    )

    data = parser.add_argument_group("training data")
    data.add_argument("--train-dir", type=Path, default=Path("data/gsv_xs/train"))
    data.add_argument("--batch-size", type=int, default=32, help="places per training batch")
    data.add_argument("--images-per-place", type=int, default=4)
    data.add_argument("--min-images-per-place", type=int, default=4)
    data.add_argument("--augmentation", choices=AUGMENTATIONS, default="randaugment")
    data.add_argument("--val-fraction", type=float, default=0.1, help="fraction of the places")
    data.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="seed of the split and of the validation queries, independent of --seed",
    )
    data.add_argument(
        "--val-max-places",
        type=int,
        help="validate on a fixed subset of the validation places (default: all)",
    )

    training = parser.add_argument_group("optimization")
    training.add_argument("--resume", type=Path, help="last.pt of the run in --output-dir")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--epochs", type=int, default=3, help="total number of epochs")
    training.add_argument(
        "--steps-per-epoch",
        type=int,
        default=1000,
        help="maximum steps; an epoch also ends when every training place was used",
    )
    training.add_argument("--optimizer", choices=("sgd", "adam", "adamw"), default="adam")
    training.add_argument("--lr-backbone", type=float, default=1e-5)
    training.add_argument("--lr-head", type=float, default=1e-4, help="aggregation layer")
    training.add_argument("--weight-decay", type=float, default=1e-4)
    training.add_argument("--scheduler", choices=("none", "cosine"), default="none")
    training.add_argument(
        "--warmup-steps", type=int, default=0, help="linear warmup, with --scheduler cosine"
    )
    training.add_argument(
        "--similarity-margin",
        type=float,
        default=0.5,
        help="cosine similarity above which images of different places are pushed apart",
    )

    evaluation = parser.add_argument_group("evaluation")
    evaluation.add_argument("--data-root", type=Path, default=Path("data"))
    evaluation.add_argument("--checkpoint", type=Path, help="trained checkpoint to evaluate")
    evaluation.add_argument(
        "--eval-pretrained",
        choices=("none", "conv4", "conv5", "both"),
        default="none",
        help="evaluate ImageNet ResNet18 + GAP without fine-tuning, cropped at this stage; "
        "results go to <output-dir>/gap_<crop>",
    )
    evaluation.add_argument(
        "--eval-datasets",
        nargs="+",
        choices=tuple(BENCHMARKS),
        default=list(BENCHMARKS),
    )
    return parser.parse_args(argv)
