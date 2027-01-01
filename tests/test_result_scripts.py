"""Check the table and figure scripts on real outputs of the synthetic dataset."""

import copy
import json
import re

import numpy as np
import pytest

from evaluation import recall_at_n
from main import main as run_main
from scripts import make_tables, plot_history, qualitative
from scripts.result_utils import expand_paths, save_figure


@pytest.fixture(scope="module")
def runs(fake_data, tmp_path_factory):
    """Train GAP with two seeds and evaluate it together with the untrained network."""
    data_root, _ = fake_data
    root = tmp_path_factory.mktemp("runs")
    common = ["--num-workers", "0", "--eval-batch-size", "32"]
    evaluate = ["--mode", "evaluate", "--data-root", str(data_root), *common]
    with pytest.MonkeyPatch.context() as patch:
        import torchvision.models

        builder = torchvision.models.resnet18
        patch.setattr(torchvision.models, "resnet18", lambda *a, weights=None, **k: builder(**k))
        for seed in (1, 2):
            folder = root / "gap" / f"gap_test_s{seed}"
            run_main(
                ["--mode", "train", "--train-dir", str(data_root / "gsv_xs/train"),
                 "--output-dir", str(folder), "--epochs", "2", "--steps-per-epoch", "2",
                 "--batch-size", "4", "--val-fraction", "0.2", "--lr-backbone", "1e-4",
                 "--seed", str(seed), *common]
            )  # fmt: skip
            run_main(
                [*evaluate, "--checkpoint", str(folder / "best.pt"), "--output-dir", str(folder)]
            )
        run_main([*evaluate, "--eval-pretrained", "both", "--output-dir", str(root / "pretrained")])
    return root


def _read(path):
    return json.loads(path.read_text())


def _write_run(folder, results, history=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(json.dumps(results))
    if history is not None:
        (folder / "training_history.json").write_text(json.dumps(history))
    return folder / "results.json"


def _cells(text, name):
    line = next(line for line in text.splitlines() if line.startswith(f"| {name} |"))
    return [cell.strip() for cell in line.strip("|").split("|")]


# Tables


def test_table_from_real_results(runs, tmp_path, capsys):
    pattern = str(runs / "**" / "results.json")
    make_tables.main([pattern, "--output-dir", str(tmp_path), "--include-conv4", "--decimals", "2"])
    assert "no results for SALAD" in capsys.readouterr().err
    text = (tmp_path / "recall.md").read_text()
    methods = [line.split(" |")[0].strip("| ") for line in text.splitlines()[2:8]]
    assert methods == list(make_tables.ROWS.values())

    row = _cells(text, "ResNet18 pre-trained (GAP, conv5)")
    assert row[1] == "512" and len(row) == 2 + 7 * 3
    results = _read(runs / "pretrained/gap_conv5/results.json")["datasets"]
    expected = [results["SF-XS"]["test"][k] for k in make_tables.RECALLS]
    assert [float(c.strip("*")) for c in row[2:5]] == pytest.approx(expected)

    # Two seeds: mean and sample standard deviation.
    values = [
        _read(runs / f"gap/gap_test_s{seed}/results.json")["datasets"]["SVOX"]["night"]["R@5"]
        for seed in (1, 2)
    ]
    column = 2 + 5 * 3 + 1
    mean, deviation = _cells(text, "GAP fine-tuned")[column].strip("*").split(" ± ")
    assert float(mean) == pytest.approx(np.mean(values), abs=0.01)
    assert float(deviation) == pytest.approx(np.std(values, ddof=1), abs=0.01)
    assert _cells(text, "NetVLAD")[1:] == ["–"] * 22
    assert "Excluded queries: SF-XS 3 of 10" in text


def test_table_over_all_queries(runs, tmp_path):
    pattern = str(runs / "pretrained/*/results.json")
    make_tables.main([pattern, "--output-dir", str(tmp_path), "--all-queries", "--decimals", "2"])
    text = (tmp_path / "recall_all_queries.md").read_text()
    row = _cells(text, make_tables.ROWS["pretrained_conv5"])
    metrics = _read(runs / "pretrained/gap_conv5/results.json")["datasets"]["SF-XS"]["test"]
    expected = [metrics["all_queries"][key] for key in make_tables.RECALLS]
    assert [float(cell) for cell in row[2:5]] == pytest.approx(expected)
    assert "conv4" not in text


def test_latex_table_is_consistent(runs, tmp_path):
    make_tables.main([str(runs / "**/results.json"), "--output-dir", str(tmp_path)])
    latex = (tmp_path / "recall.tex").read_text()
    columns = re.search(r"\\begin{tabular}{(\w+)}", latex).group(1)
    body = latex.split(r"\midrule")[1].split(r"\bottomrule")[0].strip().splitlines()
    assert len(columns) == 23 and len(body) == 5
    assert all(line.count("&") == 22 and line.endswith(r"\\") for line in body)
    for command in (r"\toprule", r"\cmidrule(lr){3-5}", r"\cmidrule(lr){21-23}", r"$\pm$"):
        assert command in latex
    assert "±" not in latex and not re.search(r"(?<!\\)%(?! Requires|\n)", latex)
    assert latex.count("{") == latex.count("}")


def test_best_values_are_compared_as_printed():
    def row(*values):
        return {"cells": [None if v is None else (v, None) for v in values] + [None] * 18}

    rows = [row(10.04, 50.0, 3.0), row(9.96, 60.0, None), row(5.0, None, None)]
    # A tie highlights both values; a value without competitors is not the best.
    assert make_tables.best_cells(rows, 1) == {(0, 0), (1, 0), (1, 1)}


def test_only_seeds_of_one_experiment_are_averaged(runs, tmp_path):
    source = runs / "gap/gap_test_s1"
    results, history = _read(source / "results.json"), _read(source / "training_history.json")
    original = str(source / "results.json")

    other = copy.deepcopy(results)
    other["source"]["sha256"] = "other"
    changed = copy.deepcopy(history)
    changed["training_config"].update(seed=9, lr_backbone=0.5)
    path = _write_run(tmp_path / "lr", other, changed)
    with pytest.raises(ValueError, match="differ in lr_backbone"):
        make_tables.load_groups([original, path])
    with pytest.raises(ValueError, match="same seed"):
        make_tables.load_groups([original, _write_run(tmp_path / "seed", other, history)])
    with pytest.raises(ValueError, match="same model"):
        make_tables.load_groups([original, _write_run(tmp_path / "copy", results, history)])

    other["model_config"]["aggregation"] = "gem"
    other["source"]["training_split_hash"] = "other"
    with pytest.raises(ValueError, match="different GSV-XS splits"):
        make_tables.load_groups([original, _write_run(tmp_path / "split", other)])


def test_expand_paths(tmp_path):
    for name in ("a", "b[1]"):
        _write_run(tmp_path / name, {})
    literal = tmp_path / "b[1]" / "results.json"
    assert expand_paths([tmp_path / "*" / "results.json", literal]) == [
        tmp_path / "a" / "results.json",
        literal,
    ]
    with pytest.raises(FileNotFoundError, match="No file matches"):
        expand_paths([tmp_path / "missing" / "*.json"])


# Training curves


def _assert_figure(output):
    pdf = output.with_name(output.name + ".pdf").read_bytes()
    assert pdf.startswith(b"%PDF")
    # Embedded TrueType fonts, with the family of the figure style.
    assert b"STIXGeneral" in pdf and b"/Type3" not in pdf
    assert output.with_name(output.name + ".png").read_bytes().startswith(b"\x89PNG")


def test_plot_history(runs, tmp_path):
    pattern = str(runs / "gap/*/training_history.json")
    plot_history.main([pattern, "--output", str(tmp_path / "margin0.5")])
    _assert_figure(tmp_path / "margin0.5")


def test_plotted_values_and_legend(runs):
    history = _read(runs / "gap/gap_test_s1/training_history.json")
    history["history"][0]["training_pairs"]["different_places_similarity"] = None
    figure = plot_history.plot_histories([history, history], ["GAP", "GAP"])
    entries = history["history"]
    loss, recall, similarity = figure.axes
    assert list(loss.lines[0].get_ydata()) == [e["mean_train_loss"] for e in entries]
    assert list(recall.lines[0].get_ydata()) == [e["validation"]["R@1"] for e in entries]
    assert np.isnan(similarity.lines[1].get_ydata()[0])
    # Two seeds of a method are one entry of the legend.
    assert [text.get_text() for text in figure.legends[0].get_texts()] == ["GAP"]
    plot_history.plt.close(figure)


def test_plot_history_needs_labels_for_different_settings(runs, tmp_path):
    source = runs / "gap/gap_test_s1/training_history.json"
    changed = _read(source)
    changed["training_config"]["similarity_margin"] = 0.3
    other = tmp_path / "training_history.json"
    other.write_text(json.dumps(changed))
    arguments = [str(source), str(other), "--output", str(tmp_path / "figure")]
    with pytest.raises(ValueError, match="similarity_margin"):
        plot_history.main(arguments)
    plot_history.main([*arguments, "--labels", "margin 0.5", "margin 0.3"])
    _assert_figure(tmp_path / "figure")
    with pytest.raises(ValueError, match="1 labels for 2 files"):
        plot_history.main([*arguments, "--labels", "one"])


def test_method_colours_do_not_depend_on_the_selection():
    assert plot_history.assign_styles(["SALAD"])["SALAD"] == plot_history.SERIES_STYLES[3]


# Qualitative results


def _qualitative(runs, data_root, output, *extra):
    checkpoint = runs / "gap/gap_test_s1/best.pt"
    qualitative.main(
        ["--checkpoint", str(checkpoint), "--data-root", str(data_root), "--num-workers", "0",
         "--output", str(output), *extra]
    )  # fmt: skip


def test_qualitative_single_model(runs, fake_data, tmp_path):
    options = ["--dataset", "sf_xs", "--num-queries", "3"]
    for name in ("first", "second"):
        _qualitative(runs, fake_data[0], tmp_path / name, *options)
    _assert_figure(tmp_path / "first")
    selection = _read(tmp_path / "first.json")
    assert selection == _read(tmp_path / "second.json")
    assert len(selection["queries"]) == 3
    for query in selection["queries"]:
        assert len(query["retrieved"]["GAP"]) == 5
        for image in query["retrieved"]["GAP"]:
            assert image["correct"] == (image["distance_m"] <= 25)


def test_qualitative_comparison(runs, fake_data, tmp_path, monkeypatch):
    """The first model is made perfect and the second always wrong on half of the queries."""
    data_root, _ = fake_data
    calls = []

    def retrieve(model, database_paths, query_paths, device, args):
        positives = qualitative.find_positives(database_paths, query_paths, 25.0)
        everything = np.arange(len(database_paths))
        fail = len(calls) > 0
        calls.append(model)
        ranked = []
        for index, found in enumerate(positives):
            wrong = np.setdiff1d(everything, found)
            head = wrong[:1] if fail and index % 2 else found[:1]
            ranked.append([*head, *[i for i in wrong if i not in head][:4]])
        return np.array(ranked)

    monkeypatch.setattr(qualitative, "retrieve", retrieve)
    compare = ["--compare", str(runs / "gap/gap_test_s2/best.pt"), "--dataset", "svox",
               "--condition", "overcast"]  # fmt: skip
    with pytest.raises(ValueError, match="different names with --labels"):
        _qualitative(runs, data_root, tmp_path / "pair", *compare)
    _qualitative(runs, data_root, tmp_path / "pair", *compare, "--labels", "A run", "B run")
    _assert_figure(tmp_path / "pair")
    selection = _read(tmp_path / "pair.json")
    assert selection["rank_1_comparison"] == {
        "queries_evaluated": 5, "only A run correct": 2, "only B run correct": 0,
        "both correct": 3, "both wrong": 0,
    }  # fmt: skip
    assert len(selection["queries"]) == 2
    for query in selection["queries"]:
        first, second = (query["retrieved"][name][0]["correct"] for name in ("A run", "B run"))
        assert first and not second


def test_models_that_agree_draw_nothing(runs, fake_data, tmp_path, capsys):
    same = str(runs / "gap/gap_test_s1/best.pt")
    _qualitative(runs, fake_data[0], tmp_path / "none", "--compare", same, "--dataset", "tokyo_xs",
                 "--labels", "one", "two")  # fmt: skip
    assert "agree on every query" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_retrieval_agrees_with_the_evaluation(runs, fake_data):
    args = qualitative.parse_args(
        ["--checkpoint", "x", "--dataset", "sf_xs", "--num-workers", "0"]
    )
    device = qualitative.torch.device("cpu")
    model = qualitative.load_model(runs / "gap/gap_test_s1/best.pt", device)
    _, database, queries = qualitative.load_test_set(fake_data[0], "sf_xs")
    positives = qualitative.find_positives(database, queries, 25.0)
    matches = qualitative.correct_matches(
        qualitative.retrieve(model, database, queries, device, args), positives
    )
    metrics = recall_at_n(
        qualitative.extract_descriptors(model, database, device, 32, 0),
        qualitative.extract_descriptors(model, queries, device, 32, 0),
        database, queries, 25.0,
    )  # fmt: skip
    assert int(matches[:, 0].sum()) == metrics["hits"]["R@1"]
    assert int(matches.any(axis=1).sum()) == metrics["hits"]["R@5"]


@pytest.mark.parametrize("extra", [["svox"], ["sf_xs", "--condition", "night"]])
def test_condition_is_only_for_svox(extra):
    with pytest.raises(SystemExit):
        qualitative.parse_args(["--checkpoint", "x", "--dataset", *extra])


def test_figure_extension_is_ignored(tmp_path):
    figure = plot_history.plt.figure()
    assert save_figure(figure, tmp_path / "plot.pdf") == tmp_path / "plot"
    plot_history.plt.close(figure)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["plot.pdf", "plot.png"]
