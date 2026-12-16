"""CPU smoke test: train, resume and evaluate every available aggregation.

For each aggregation the test runs, on the synthetic dataset:

1. an uninterrupted training of 2 epochs x 3 steps;
2. a training of 1 epoch, then a resume from its ``last.pt`` up to epoch 2;
3. a full evaluation (SF-XS, Tokyo-XS, five SVOX conditions) of ``best.pt``.

The resumed run must end with the same weights and losses as the
uninterrupted one. Aggregations that ``main.py`` does not accept yet, or whose
code still raises ``NotImplementedError``, are skipped, so the test covers each
method as soon as it is implemented.
"""

import contextlib
import io
import json
import math

import pytest
import torch

from main import main
from parser import parse_args

AGGREGATIONS = ("gap", "gem", "netvlad", "salad")
RECALL_KEYS = ("R@1", "R@5", "R@10", "R@20")
EPOCHS = 2
STEPS_PER_EPOCH = 3


def _parse_error(argv):
    """Return None if ``argv`` is accepted by the CLI, else the argparse message."""
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            parse_args(argv)
    except SystemExit:
        return stderr.getvalue()
    return None


def _aggregation_args(aggregation):
    error = _parse_error(["--mode", "train", "--aggregation", aggregation])
    if error is None:
        return ["--aggregation", aggregation]
    if "unrecognized arguments" in error:
        if aggregation == "gem":
            # main.py has no --aggregation option yet and always trains GeM.
            return []
        pytest.skip(f"main.py has no --aggregation option yet; cannot train {aggregation}")
    pytest.skip(f"main.py does not accept --aggregation {aggregation} yet")


def _train_args(data_root, output_dir, aggregation_args, epochs):
    return [
        "--mode", "train",
        "--backbone", "resnet18",
        *aggregation_args,
        "--train-dir", str(data_root / "gsv_xs/train"),
        "--output-dir", str(output_dir),
        "--epochs", str(epochs),
        "--steps-per-epoch", str(STEPS_PER_EPOCH),
        "--batch-size", "4",
        "--images-per-place", "4",
        "--min-images-per-place", "4",
        "--val-fraction", "0.1",
        # Large enough for a lost optimizer state to change the weights visibly.
        "--learning-rate", "0.01",
        "--num-workers", "0",
        "--eval-batch-size", "16",
        "--seed", "0",
    ]


def _assert_same_tensors(expected, actual, where=""):
    """Recursively compare nested dicts / lists of tensors for exact equality."""
    if isinstance(expected, torch.Tensor):
        assert torch.equal(expected, actual), where
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys(), where
        for key in expected:
            _assert_same_tensors(expected[key], actual[key], f"{where}/{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual), where
        for index, (left, right) in enumerate(zip(expected, actual)):
            _assert_same_tensors(left, right, f"{where}[{index}]")
    else:
        assert expected == actual, where


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _history(run_dir):
    return json.loads((run_dir / "training_history.json").read_text())


@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_train_resume_evaluate(aggregation, fake_data, offline_weights, tmp_path):
    data_root, manifest = fake_data
    aggregation_args = _aggregation_args(aggregation)
    full_run = tmp_path / "full"
    resumed_run = tmp_path / "resumed"

    # 1. Uninterrupted training. The first call also detects code that is
    # still a placeholder.
    try:
        main(_train_args(data_root, full_run, aggregation_args, EPOCHS))
    except NotImplementedError as exc:
        pytest.skip(f"{aggregation}: not implemented yet ({exc})")

    for name in ("last.pt", "best.pt", "training_history.json"):
        assert (full_run / name).is_file(), name
    full_history = _history(full_run)
    assert [entry["epoch"] for entry in full_history["history"]] == list(range(1, EPOCHS + 1))
    for entry in full_history["history"]:
        assert math.isfinite(entry["mean_train_loss"])
        recalls = [entry[f"validation_{key}"] for key in RECALL_KEYS]
        assert all(0.0 <= value <= 100.0 for value in recalls)
        assert recalls == sorted(recalls)
    full_last = _load(full_run / "last.pt")
    assert full_last["epoch"] == EPOCHS
    assert full_last["training_split_hash"]

    # 2. Interrupted after one epoch, then resumed from last.pt.
    main(_train_args(data_root, resumed_run, aggregation_args, 1))
    assert _load(resumed_run / "last.pt")["epoch"] == 1
    main(
        _train_args(data_root, resumed_run, aggregation_args, EPOCHS)
        + ["--resume", str(resumed_run / "last.pt")]
    )
    resumed_last = _load(resumed_run / "last.pt")
    resumed_history = _history(resumed_run)
    assert resumed_last["epoch"] == EPOCHS
    assert resumed_last["training_split_hash"] == full_last["training_split_hash"]
    assert [entry["epoch"] for entry in resumed_history["history"]] == list(range(1, EPOCHS + 1))
    for full_entry, resumed_entry in zip(full_history["history"], resumed_history["history"]):
        assert resumed_entry == full_entry
    # Both runs execute in the same process on CPU, so a correct resume
    # reproduces the uninterrupted run exactly.
    _assert_same_tensors(full_last["model_state_dict"], resumed_last["model_state_dict"])
    _assert_same_tensors(
        full_last["optimizer_state_dict"]["state"],
        resumed_last["optimizer_state_dict"]["state"],
    )

    # 3. Full evaluation of the best checkpoint.
    main(
        [
            "--mode", "evaluate",
            "--data-root", str(data_root),
            "--checkpoint", str(full_run / "best.pt"),
            "--output-dir", str(full_run),
            "--num-workers", "0",
            "--eval-batch-size", "16",
        ]
    )
    results = json.loads((full_run / "results.json").read_text())
    assert results, "results.json is empty"
    for model_name, model_results in results.items():
        assert set(model_results) == set(manifest["test_sets"]), model_name
        for dataset_name, expected in manifest["test_sets"].items():
            subsets = model_results[dataset_name]
            assert set(subsets) == set(expected["queries"]), (model_name, dataset_name)
            for subset, expected_queries in expected["queries"].items():
                metrics = subsets[subset]
                where = (model_name, dataset_name, subset)
                assert metrics["queries"] == expected_queries["queries"], where
                assert (
                    metrics["queries_without_positives"]
                    == expected_queries["queries_without_positives"]
                ), where
                assert metrics["positive_distance_threshold_m"] == 25.0, where
                recalls = [metrics[key] for key in RECALL_KEYS]
                assert recalls == sorted(recalls), where
                # Queries without positives can never be hits.
                ceiling = 100.0 * (
                    1 - metrics["queries_without_positives"] / metrics["queries"]
                )
                assert all(0.0 <= value <= ceiling + 0.01 for value in recalls), where
