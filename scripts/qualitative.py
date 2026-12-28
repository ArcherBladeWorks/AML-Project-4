"""Show queries of a test set with the first images retrieved by one or two models.

Retrieved images have a green border when they are within the distance
threshold of the query and a red one otherwise; the distance is printed below
each image. Queries are drawn at random with a fixed seed among those with at
least one positive, the ones counted by the recall. With ``--compare`` they are
drawn among the queries that exactly one of the two models gets right at
rank 1. The selection is saved in a JSON file next to the figure.

Usage:
    python scripts/qualitative.py --checkpoint runs/gem/RUN/best.pt \
        --data-root data --dataset tokyo_xs --output artifacts/figures/gem_tokyo
    python scripts/qualitative.py --checkpoint runs/gap/RUN/best.pt \
        --compare runs/salad/RUN/best.pt --dataset svox --condition night
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from datasets.test_dataset import (  # noqa: E402
    BENCHMARKS,
    benchmark_sets,
    coordinates_from_paths,
)
from datasets.transforms import list_images  # noqa: E402
from evaluation import RECALL_VALUES, extract_descriptors, find_positives  # noqa: E402
from models import VPRModel  # noqa: E402
from scripts.result_utils import FIGURE_STYLE, METHOD_NAMES, save_figure  # noqa: E402
from utils import load_checkpoint  # noqa: E402

RETRIEVED = 5
CONDITIONS = ("snow", "rain", "sun", "night", "overcast")
CORRECT_COLOR, WRONG_COLOR = "#0aac23", "#dc3c3d"
# Pixels of the longest side in the figure: enough for print, and a small PDF.
THUMBNAIL_SIZE = 400


def load_model(path, device):
    checkpoint = load_checkpoint(path)
    model = VPRModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def load_test_set(data_root, dataset, condition=None):
    """Return the name of the test set, its database images and its query images."""
    ((name, database_folder, query_sets),) = benchmark_sets(data_root, (dataset,))
    subset = condition or "test"
    folder = dict(query_sets)[subset]
    title = name if condition is None else f"{name} {condition}"
    return title, list_images(database_folder), list_images(folder)


def retrieve(model, database_paths, query_paths, device, args):
    """Return the indices of the most similar database images, one row per query."""
    database = torch.from_numpy(
        extract_descriptors(model, database_paths, device, args.batch_size, args.num_workers)
    ).to(device)
    queries = torch.from_numpy(
        extract_descriptors(model, query_paths, device, args.batch_size, args.num_workers)
    )
    # Same K as the recall, so that equal similarities are ranked in the same way.
    k = min(max(RECALL_VALUES), len(database_paths))
    ranked = [
        (batch.to(device) @ database.T).topk(k, dim=1).indices.cpu() for batch in queries.split(256)
    ]
    return torch.cat(ranked).numpy()[:, :RETRIEVED]


def correct_matches(predictions, positives):
    """Return a boolean array that marks the retrieved images that are positives."""
    return np.array([np.isin(ranked, found) for ranked, found in zip(predictions, positives)])


def draw_queries(candidates, count, seed):
    """Draw up to ``count`` elements without repetition, in increasing order."""
    candidates = np.asarray(candidates)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(candidates, size=min(count, len(candidates)), replace=False))


def _show(axis, path, color=None):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE))
        axis.imshow(np.asarray(image))
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(color is not None)
        spine.set_edgecolor(color)
        spine.set_linewidth(2)


def plot_retrievals(examples, labels):
    """Draw one row per query and model: the query, then the retrieved images.

    ``examples`` is a list of ``{"query": path, "retrieved": [[(path, distance,
    correct), ...] for each model]}``.
    """
    models = len(labels)
    columns = 1 + max(len(ranked) for example in examples for ranked in example["retrieved"])
    rows = len(examples) * models
    with plt.rc_context(FIGURE_STYLE):
        figure, axes = plt.subplots(
            rows, columns, figsize=(7.0, 1.12 * rows + 0.2), squeeze=False, layout="constrained"
        )
        figure.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
        for axis in axes.flat:
            axis.axis("off")
        for column in range(columns):
            axes[0, column].set_title(f"Rank {column}" if column else "Query")
        for index, example in enumerate(examples):
            for model_index, ranked in enumerate(example["retrieved"]):
                row = index * models + model_index
                query_axis = axes[row, 0]
                query_axis.axis("on")
                _show(query_axis, example["query"])
                if models > 1:
                    query_axis.set_ylabel(labels[model_index])
                for column, (path, distance, correct) in enumerate(ranked, start=1):
                    axis = axes[row, column]
                    axis.axis("on")
                    _show(axis, path, CORRECT_COLOR if correct else WRONG_COLOR)
                    axis.set_xlabel(format_distance(distance), fontsize=7, labelpad=2)
    return figure


def format_distance(metres):
    """Write the distance; one decimal below 100 m, where the threshold lies."""
    if metres < 100:
        return f"{metres:.1f} m"
    return f"{metres:.0f} m" if metres < 1000 else f"{metres / 1000:.1f} km"


def model_labels(models, names=None):
    """Return the names given on the command line or those of the aggregations."""
    if names is not None:
        if len(names) != len(models):
            raise ValueError(f"--labels needs {len(models)} names, one per checkpoint.")
    else:
        aggregations = [model.config["aggregation"] for model in models]
        names = [METHOD_NAMES.get(name, name) for name in aggregations]
    if len(set(names)) < len(names):
        raise ValueError(f"Both models are named {names[0]}: give different names with --labels.")
    return list(names)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Show queries with the images retrieved by one or two models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--compare",
        type=Path,
        help="second checkpoint: show queries that only one of the two models gets right at rank 1",
    )
    parser.add_argument("--labels", nargs="+", help="names of the models in the figure")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=tuple(BENCHMARKS), required=True)
    parser.add_argument("--condition", choices=CONDITIONS, help="query set, only for svox")
    parser.add_argument("--num-queries", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42, help="seed of the choice of the queries")
    parser.add_argument("--positive-dist-threshold", type=float, default=25.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/figures/qualitative"),
        help="path without extension; a PDF, a PNG and a JSON file are written",
    )
    args = parser.parse_args(argv)
    if (args.dataset == "svox") != (args.condition is not None):
        parser.error("--condition is required with --dataset svox and only valid there")
    if args.num_queries < 1:
        parser.error("--num-queries must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = [path for path in (args.checkpoint, args.compare) if path is not None]
    models = [load_model(path, device) for path in checkpoints]
    labels = model_labels(models, args.labels)

    title, database_paths, query_paths = load_test_set(args.data_root, args.dataset, args.condition)
    positives = find_positives(database_paths, query_paths, args.positive_dist_threshold)
    evaluated = np.flatnonzero([len(indices) > 0 for indices in positives])
    if len(evaluated) == 0:
        raise ValueError(f"{title}: no query has a positive.")
    print(f"{title}: {len(evaluated)} of {len(query_paths)} queries have at least one positive")

    if args.compare is None:
        # Only the drawn queries are needed, not the descriptors of all of them.
        evaluated = draw_queries(evaluated, args.num_queries, args.seed)
    kept_paths = [query_paths[index] for index in evaluated]
    kept_positives = [positives[index] for index in evaluated]
    predictions = [retrieve(model, database_paths, kept_paths, device, args) for model in models]
    correct = [correct_matches(ranked, kept_positives) for ranked in predictions]

    summary = {
        "test_set": title,
        "seed": args.seed,
        "positive_distance_threshold_m": args.positive_dist_threshold,
        "models": [
            {"label": label, "checkpoint": str(path)} for label, path in zip(labels, checkpoints)
        ],
    }
    if args.compare is None:
        chosen = np.arange(len(evaluated))
    else:
        first, second = (matches[:, 0] for matches in correct)
        counts = {
            "queries_evaluated": len(evaluated),
            f"only {labels[0]} correct": int((first & ~second).sum()),
            f"only {labels[1]} correct": int((second & ~first).sum()),
            "both correct": int((first & second).sum()),
            "both wrong": int((~first & ~second).sum()),
        }
        summary["rank_1_comparison"] = counts
        print("Rank 1: " + ", ".join(f"{name}: {value}" for name, value in counts.items()))
        candidates = np.flatnonzero(first != second)
        if len(candidates) == 0:
            print("The two models agree on every query at rank 1: no figure to draw.")
            return
        chosen = draw_queries(candidates, args.num_queries, args.seed)
    if len(chosen) < args.num_queries:
        print(f"Only {len(chosen)} queries available instead of {args.num_queries}")

    database_xy = coordinates_from_paths(database_paths)
    query_xy = coordinates_from_paths(kept_paths)
    examples = []
    for index in chosen:
        retrieved = []
        for ranked, matches in zip(predictions, correct):
            distances = np.linalg.norm(database_xy[ranked[index]] - query_xy[index], axis=1)
            retrieved.append(
                [
                    (database_paths[i], float(distance), bool(match))
                    for i, distance, match in zip(ranked[index], distances, matches[index])
                ]
            )
        examples.append({"query": kept_paths[index], "retrieved": retrieved})
    summary["queries"] = [
        {
            "query": example["query"].name,
            "retrieved": {
                label: [
                    {"image": path.name, "distance_m": round(distance, 2), "correct": match}
                    for path, distance, match in ranked
                ]
                for label, ranked in zip(labels, example["retrieved"])
            },
        }
        for example in examples
    ]

    figure = plot_retrievals(examples, labels)
    output = save_figure(figure, args.output)
    plt.close(figure)
    selection_path = output.with_name(output.name + ".json")
    selection_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {selection_path}")


if __name__ == "__main__":
    main()
