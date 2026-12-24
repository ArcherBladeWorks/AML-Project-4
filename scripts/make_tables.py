"""Build the recall table from the ``results.json`` files of the evaluations.

Rows are the network without fine-tuning and the fine-tuned aggregations;
columns are the descriptor dimensionality and R@1, R@5 and R@10 on SF-XS,
Tokyo-XS and each SVOX condition. Several files of one method are treated as
training seeds and reported as mean and sample standard deviation.

Usage:
    python scripts/make_tables.py "runs/pretrained/*/results.json" \
        "runs/*/*_final_s*/results.json" --output-dir artifacts/tables
"""

import argparse
import statistics
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.result_utils import (  # noqa: E402
    METHOD_NAMES,
    different_settings,
    expand_paths,
    experiment_settings,
    read_json,
)

RECALLS = ("R@1", "R@5", "R@10")
# Title of the column group, test set and subset in results.json.
TEST_SETS = (
    ("SF-XS", "SF-XS", "test"),
    ("Tokyo-XS", "Tokyo-XS", "test"),
    ("SVOX snow", "SVOX", "snow"),
    ("SVOX rain", "SVOX", "rain"),
    ("SVOX sun", "SVOX", "sun"),
    ("SVOX night", "SVOX", "night"),
    ("SVOX overcast", "SVOX", "overcast"),
)
PRETRAINED = "pretrained_conv5"
PRETRAINED_CONV4 = "pretrained_conv4"
ROWS = {
    PRETRAINED: "ResNet18 pre-trained (GAP, conv5)",
    PRETRAINED_CONV4: "ResNet18 pre-trained (GAP, conv4)",
    "gap": "GAP fine-tuned",
    **{key: name for key, name in METHOD_NAMES.items() if key != "gap"},
}


def warn(message):
    print(f"Warning: {message}", file=sys.stderr)


def row_key(path, results):
    """Return the table row of one ``results.json``."""
    config = results["model_config"]
    if config["backbone"] != "resnet18":
        raise ValueError(f"{path}: the table is for ResNet18, not {config['backbone']}.")
    if results["source"]["checkpoint"] is None:
        key = f"pretrained_{config['crop_layer']}"
    else:
        key = config["aggregation"]
    if key not in ROWS:
        raise ValueError(f"{path}: no table row for {key!r}.")
    return key


def _check_repetitions(name, runs):
    """Raise an error if the runs of one row are not the same experiment with other seeds."""
    reference_path, reference = runs[0]
    weights = {}
    for path, results in runs:
        identity = results["source"].get("sha256")
        if identity in weights:
            raise ValueError(f"{name}: {path} and {weights[identity]} are the same model.")
        weights[identity] = path
        differences = different_settings(reference["model_config"], results["model_config"])
        if reference["descriptor_dim"] != results["descriptor_dim"]:
            differences.append("descriptor_dim")
        if differences:
            raise ValueError(
                f"{name}: {reference_path} and {path} differ in {', '.join(differences)}; "
                "only runs that differ in the seed can be averaged."
            )
    if len(runs) == 1:
        return

    # results.json does not hold the training settings: they are in the history
    # that the training writes in the same folder.
    settings, seeds = {}, {}
    for path, _ in runs:
        history_path = Path(path).parent / "training_history.json"
        if not history_path.is_file():
            warn(f"{name}: {history_path} not found, cannot check that only the seed changes.")
            continue
        history = read_json(history_path)
        seed = history["training_config"]["seed"]
        if seed in seeds:
            raise ValueError(f"{name}: {path} and {seeds[seed]} have the same seed ({seed}).")
        seeds[seed] = path
        settings[path] = experiment_settings(history["model_config"], history["training_config"])
    for path, values in settings.items():
        first = next(iter(settings))
        differences = different_settings(settings[first], values)
        if differences:
            raise ValueError(
                f"{name}: {first} and {path} differ in {', '.join(differences)}; "
                "only runs that differ in the seed can be averaged."
            )


def _check_comparable(groups):
    """Check that all files follow the same protocol, on the same data."""
    runs = [run for group in groups.values() for run in group]
    reference_path, reference = runs[0]
    for path, results in runs[1:]:
        key = "positive_distance_threshold_m"
        if results[key] != reference[key]:
            raise ValueError(f"{reference_path} and {path} use different distance thresholds.")
    for title, dataset, subset in TEST_SETS:
        sizes = {}
        for path, results in runs:
            metrics = results["datasets"].get(dataset, {}).get(subset)
            if metrics is not None:
                size = tuple(
                    metrics[k] for k in ("queries", "queries_evaluated", "database_images")
                )
                sizes.setdefault(size, path)
        if len(sizes) > 1:
            files = " and ".join(map(str, sizes.values()))
            raise ValueError(f"{title}: {files} were evaluated on different images.")

    trained = [run for run in runs if run[1]["source"]["checkpoint"] is not None]
    if len({results["source"]["training_split_hash"] for _, results in trained}) > 1:
        raise ValueError("The fine-tuned models were trained on different GSV-XS splits.")
    for description, values in (
        ("crop layer", {r["model_config"]["crop_layer"] for _, r in trained}),
        ("first trained stage", {r["model_config"]["train_from"] for _, r in trained}),
        ("checkpoint file", {r["source"]["checkpoint"] for _, r in trained}),
    ):
        if len(values) > 1:
            warn(f"the fine-tuned models differ in {description}: {', '.join(sorted(values))}")


def load_groups(paths):
    """Read the files and return ``{row: [(path, results), ...]}`` after checking them."""
    groups = {}
    for path in paths:
        results = read_json(path)
        groups.setdefault(row_key(path, results), []).append((path, results))
    for key, runs in groups.items():
        _check_repetitions(ROWS[key], runs)
    _check_comparable(groups)
    return groups


def recall_value(metrics, recall, all_queries=False):
    """Return a recall from the number of hits, without the rounding of the file."""
    total = metrics["queries" if all_queries else "queries_evaluated"]
    return 100 * metrics["hits"][recall] / total


def build_table(groups, include_conv4=False, all_queries=False):
    """Return one dictionary per row; a cell is ``(mean, deviation or None)`` or ``None``."""
    rows = []
    for key, name in ROWS.items():
        runs = groups.get(key, [])
        if key == PRETRAINED_CONV4 and not include_conv4:
            continue
        if not runs:
            warn(f"no results for {name}: the row is empty.")
        cells = []
        for title, dataset, subset in TEST_SETS:
            metrics = [r["datasets"].get(dataset, {}).get(subset) for _, r in runs]
            available = [m for m in metrics if m is not None]
            if available and len(available) < len(runs):
                raise ValueError(f"{name}: {title} is missing in some of the {len(runs)} runs.")
            for recall in RECALLS:
                values = [recall_value(m, recall, all_queries) for m in available]
                if not values:
                    cells.append(None)
                    continue
                deviation = statistics.stdev(values) if len(values) > 1 else None
                cells.append((statistics.fmean(values), deviation))
        rows.append(
            {
                "name": name,
                "dimension": runs[0][1]["descriptor_dim"] if runs else None,
                "runs": len(runs),
                "cells": cells,
            }
        )
    return rows


def best_cells(rows, decimals):
    """Return the ``(row, column)`` positions of the best value of each column.

    Values are compared as printed, so equal numbers are all highlighted. A
    column with a single value has no best one.
    """
    best = set()
    for column in range(len(TEST_SETS) * len(RECALLS)):
        values = {
            index: round(row["cells"][column][0], decimals)
            for index, row in enumerate(rows)
            if row["cells"][column] is not None
        }
        if len(values) > 1:
            maximum = max(values.values())
            best.update((index, column) for index, v in values.items() if v == maximum)
    return best


def table_notes(groups, rows, all_queries):
    """Describe the metric, the excluded queries and the repeated runs."""
    threshold = next(iter(groups.values()))[0][1]["positive_distance_threshold_m"]
    if all_queries:
        notes = [
            f"Recall (%) over all queries, positives within {threshold:g} m; "
            "queries without positives count as errors."
        ]
    else:
        notes = [f"Recall (%) over the queries with at least one positive within {threshold:g} m."]
    action = "Without positives" if all_queries else "Excluded queries"
    counts = []
    for title, dataset, subset in TEST_SETS:
        for _, results in (run for runs in groups.values() for run in runs):
            metrics = results["datasets"].get(dataset, {}).get(subset)
            if metrics is not None:
                if metrics["queries_without_positives"]:
                    counts.append(
                        f"{title} {metrics['queries_without_positives']} of {metrics['queries']}"
                    )
                break
    if counts:
        notes.append(f"{action}: {', '.join(counts)}.")
    repeated = [f"{row['name']} {row['runs']}" for row in rows if row["runs"] > 1]
    if repeated:
        notes.append(
            f"Mean ± sample standard deviation over training seeds ({', '.join(repeated)})."
        )
    return " ".join(notes)


def _cell_text(cell, decimals, plus_minus):
    if cell is None:
        return None
    mean, deviation = cell
    text = f"{mean:.{decimals}f}"
    return text if deviation is None else f"{text}{plus_minus}{deviation:.{decimals}f}"


def _body(rows, decimals, plus_minus, bold, missing):
    best = best_cells(rows, decimals)
    for index, row in enumerate(rows):
        line = [row["name"], missing if row["dimension"] is None else str(row["dimension"])]
        for column, cell in enumerate(row["cells"]):
            text = _cell_text(cell, decimals, plus_minus) or missing
            line.append(bold.format(text) if (index, column) in best else text)
        yield line


def to_markdown(rows, notes, decimals=1):
    header = ["Method", "Dim."]
    header += [f"{title} {recall}" for title, _, _ in TEST_SETS for recall in RECALLS]
    lines = [header, ["---"] + ["---:"] * (len(header) - 1)]
    lines += _body(rows, decimals, " ± ", "**{}**", "–")
    return "\n".join(f"| {' | '.join(line)} |" for line in lines) + f"\n\n{notes}\n"


def to_latex(rows, notes, decimals=1, label="tab:recall"):
    """Return a ``table*`` environment that needs the booktabs and graphicx packages."""
    size = len(RECALLS)
    groups = [rf"\multicolumn{{{size}}}{{c}}{{{title}}}" for title, _, _ in TEST_SETS]
    rules = [
        rf"\cmidrule(lr){{{3 + size * i}-{2 + size * (i + 1)}}}" for i in range(len(TEST_SETS))
    ]
    body = _body(rows, decimals, r"\,$\pm$\,", r"\textbf{{{}}}", "--")
    caption = notes.replace("%", r"\%").replace("±", r"$\pm$")
    return "\n".join(
        [
            r"% Requires \usepackage{booktabs} and \usepackage{graphicx}.",
            r"\begin{table*}[t]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\resizebox{\textwidth}{!}{%",
            rf"\begin{{tabular}}{{lr{'c' * size * len(TEST_SETS)}}}",
            r"\toprule",
            " & ".join(["", "", *groups]).strip() + r" \\",
            "".join(rules),
            " & ".join(["Method", "Dim.", *RECALLS * len(TEST_SETS)]) + r" \\",
            r"\midrule",
            *(" & ".join(line) + r" \\" for line in body),
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table*}",
            "",
        ]
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build the Markdown and LaTeX recall tables from results.json files."
    )
    parser.add_argument("results", nargs="+", help="results.json files or quoted glob patterns")
    parser.add_argument(
        "--all-queries",
        action="store_true",
        help="recall over all queries instead of those with at least one positive",
    )
    parser.add_argument(
        "--include-conv4",
        action="store_true",
        help="add the row of the network without fine-tuning cropped at conv4",
    )
    parser.add_argument("--decimals", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tables"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    groups = load_groups(expand_paths(args.results))
    if not args.include_conv4 and groups.pop(PRETRAINED_CONV4, None):
        print("The conv4 results without fine-tuning are left out; add them with --include-conv4.")
    if not groups:
        raise ValueError("No results left for the table.")
    if args.include_conv4 and PRETRAINED_CONV4 not in groups:
        raise ValueError("--include-conv4 needs the results.json of the conv4 evaluation.")
    rows = build_table(groups, args.include_conv4, args.all_queries)
    notes = table_notes(groups, rows, args.all_queries)
    markdown = to_markdown(rows, notes, args.decimals)
    label = "tab:recall-all-queries" if args.all_queries else "tab:recall"
    latex = to_latex(rows, notes, args.decimals, label)
    print(markdown)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = "recall_all_queries" if args.all_queries else "recall"
    for extension, text in ((".md", markdown), (".tex", latex)):
        path = args.output_dir / f"{stem}{extension}"
        path.write_text(text, encoding="utf-8")
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
