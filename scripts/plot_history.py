"""Plot loss, validation R@1 and pair similarities from ``training_history.json`` files.

Every method has one colour and one marker. Runs that differ only in the seed
share them and appear once in the legend; runs of the same method with other
differences need explicit names with ``--labels``.

Usage:
    python scripts/plot_history.py "runs/*/*_final_s42/training_history.json" \
        --output artifacts/figures/training
    python scripts/plot_history.py run1/training_history.json run2/training_history.json \
        --labels "margin 0.3" "margin 0.5" --output artifacts/figures/margin
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.result_utils import (  # noqa: E402
    FIGURE_STYLE,
    METHOD_NAMES,
    different_settings,
    expand_paths,
    experiment_settings,
    read_json,
    save_figure,
)

# The order of the colours keeps neighbours distinguishable with colour vision
# deficiencies; the markers do not rely on colour at all.
SERIES_STYLES = (
    ("#257de0", "o"),
    ("#f47230", "s"),
    ("#00b894", "^"),
    ("#f2a600", "D"),
    ("#ee7fac", "v"),
    ("#008a17", "P"),
    ("#6a4ce2", "X"),
    ("#ec4647", "*"),
)
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def method_name(history):
    aggregation = history["model_config"]["aggregation"]
    return METHOD_NAMES.get(aggregation, aggregation)


def assign_styles(labels):
    """Map each label to a colour and a marker, always the same ones for the four methods."""
    names = list(dict.fromkeys(labels))
    methods = list(METHOD_NAMES.values())
    if set(names) <= set(methods):
        return {name: SERIES_STYLES[methods.index(name)] for name in names}
    if len(names) > len(SERIES_STYLES):
        raise ValueError(f"At most {len(SERIES_STYLES)} different labels fit in one figure.")
    return dict(zip(names, SERIES_STYLES))


def check_runs(paths, histories, labels):
    """Check that a label is one experiment and warn when recalls are not comparable."""
    first = {}
    for path, history, label in zip(paths, histories, labels):
        if not history["history"]:
            raise ValueError(f"{path} has no completed epoch.")
        settings = experiment_settings(history["model_config"], history["training_config"])
        if label not in first:
            first[label] = (path, settings)
            continue
        other_path, other_settings = first[label]
        differences = different_settings(other_settings, settings)
        if differences:
            raise ValueError(
                f"{other_path} and {path} have the same label {label!r} but differ in "
                f"{', '.join(differences)}; give different names with --labels."
            )
    protocols = {
        (h["training_split_hash"], h["training_config"]["val_max_places"]) for h in histories
    }
    if len(protocols) > 1:
        print(
            "Warning: the runs use different validation images, their R@1 is not comparable.",
            file=sys.stderr,
        )


def plot_histories(histories, labels):
    """Return a figure with loss, validation R@1 and pair similarities per epoch."""
    styles = assign_styles(labels)
    panels = (
        ("Training loss", (("-", lambda e: e["mean_train_loss"]),)),
        ("Validation R@1 (%)", (("-", lambda e: e["validation"]["R@1"]),)),
        (
            "Mean cosine similarity",
            (
                ("-", lambda e: e["training_pairs"]["same_place_similarity"]),
                ("--", lambda e: e["training_pairs"]["different_places_similarity"]),
            ),
        ),
    )
    with plt.rc_context(FIGURE_STYLE):
        figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), layout="constrained")
        for axis, (title, series) in zip(axes, panels):
            for history, label in zip(histories, labels):
                color, marker = styles[label]
                epochs = [entry["epoch"] for entry in history["history"]]
                for line_style, value in series:
                    # Without pairs of one kind the similarity is null.
                    values = [value(entry) for entry in history["history"]]
                    values = [float("nan") if v is None else v for v in values]
                    axis.plot(
                        epochs, values, color=color, linestyle=line_style, linewidth=1.3,
                        marker=marker, markersize=4, markeredgecolor="white",
                        markeredgewidth=0.4,
                    )  # fmt: skip
            axis.set_xlabel("Epoch", color=INK)
            axis.set_ylabel(title, color=INK)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
            axis.grid(axis="y", color=GRID, linewidth=0.5)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(colors=MUTED, width=0.6, length=2.5)
        pair_styles = [
            Line2D([], [], color=MUTED, linestyle=style, linewidth=1.3, label=name)
            for style, name in (("-", "same place"), ("--", "different places"))
        ]
        # Above the axes, where it cannot cover the curves.
        axes[2].legend(
            handles=pair_styles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2,
            frameon=False, fontsize=7, handlelength=2.2, columnspacing=1.2,
        )  # fmt: skip
        methods = [
            Line2D([], [], color=color, marker=marker, markersize=4, linewidth=1.3, label=label)
            for label, (color, marker) in styles.items()
        ]
        figure.legend(
            handles=methods, loc="outside lower center", ncols=min(4, len(methods)), frameon=False
        )
    return figure


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Plot loss, validation R@1 and pair similarities for each epoch."
    )
    parser.add_argument(
        "histories", nargs="+", help="training_history.json files or quoted glob patterns"
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        help="one legend name per file, in the order of the files (default: the method name)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/figures/training_history"),
        help="path without extension; a PDF and a PNG are written",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    paths = expand_paths(args.histories)
    histories = [read_json(path) for path in paths]
    labels = args.labels or [method_name(history) for history in histories]
    if len(labels) != len(paths):
        files = "\n".join(f"  {path}" for path in paths)
        raise ValueError(f"{len(labels)} labels for {len(paths)} files:\n{files}")
    check_runs(paths, histories, labels)
    for path, label in zip(paths, labels):
        print(f"{label}: {path}")
    figure = plot_histories(histories, labels)
    save_figure(figure, args.output)
    plt.close(figure)


if __name__ == "__main__":
    main()
