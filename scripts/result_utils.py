"""Helpers shared by the scripts that turn run outputs into tables and figures."""

import glob
import json
from pathlib import Path

METHOD_NAMES = {"gap": "GAP", "gem": "GeM", "netvlad": "NetVLAD", "salad": "SALAD"}

# Runs that differ only in these settings are repetitions of the same experiment.
REPETITION_SETTINGS = ("seed", "num_workers")

# Text sizes and embedded fonts suited to a two-column paper.
FIGURE_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
}


def expand_paths(patterns):
    """Return the files matching paths or glob patterns, without repetitions.

    ``**`` matches any number of folders. A pattern without matches is an error,
    so that a mistyped path never results in a silently incomplete output.
    """
    files = {}
    for pattern in map(str, patterns):
        # A literal path may contain characters that are special in a pattern.
        matches = [pattern] if Path(pattern).is_file() else glob.glob(pattern, recursive=True)
        matches = sorted(match for match in matches if Path(match).is_file())
        if not matches:
            raise FileNotFoundError(f"No file matches {pattern}")
        for match in matches:
            files.setdefault(Path(match).resolve(), Path(match))
    return list(files.values())


def read_json(path):
    return json.loads(Path(path).read_text())


def experiment_settings(model_config, training_config):
    """Return the settings that must be equal in the repetitions of an experiment."""
    training = {k: v for k, v in training_config.items() if k not in REPETITION_SETTINGS}
    return {**model_config, **training}


def different_settings(first, second):
    """List the names of the settings that are not equal in the two dictionaries."""
    return sorted(k for k in {*first, *second} if first.get(k) != second.get(k))


def save_figure(figure, output):
    """Save ``<output>.pdf`` and ``<output>.png``; an image extension is ignored."""
    import matplotlib  # Not needed by the tables.

    output = Path(output)
    if output.suffix.lower() in (".pdf", ".png"):
        output = output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in (".pdf", ".png"):
        # Not with_suffix: a run name may contain a dot, e.g. margin0.5.
        path = output.with_name(output.name + extension)
        # Fonts are resolved when the figure is written, not when it is built.
        with matplotlib.rc_context(FIGURE_STYLE):
            figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"Saved {path}")
    return output
