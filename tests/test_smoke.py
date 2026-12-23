"""CPU smoke tests: train, interrupt, resume and evaluate on the synthetic dataset.

The end-to-end test runs for every aggregation; those whose code still raises
``NotImplementedError`` are skipped and are covered as soon as they are
implemented.
"""

import copy
import json
import math

import pytest
import torch

import evaluation
import training
from main import main
from models import AGGREGATORS, Aggregator
from parser import parse_args
from utils import load_checkpoint

RECALL_KEYS = ("R@1", "R@5", "R@10", "R@20")
TIMING_KEYS = (
    "train_seconds", "validation_seconds", "seconds", "steps_per_second", "peak_gpu_memory_mb",
)
EPOCHS = 2
STEPS_PER_EPOCH = 3

pytestmark = pytest.mark.usefixtures("offline_weights")


def _train_args(data_root, output_dir, *extra):
    return [
        "--mode", "train",
        "--train-dir", str(data_root / "gsv_xs/train"),
        "--output-dir", str(output_dir),
        "--epochs", str(EPOCHS),
        "--steps-per-epoch", str(STEPS_PER_EPOCH),
        "--batch-size", "4",
        "--val-fraction", "0.2",
        # Large enough for a lost optimizer state to change the weights visibly.
        "--lr-backbone", "0.01",
        "--num-workers", "0",
        "--eval-batch-size", "16",
        *extra,
    ]  # fmt: skip


def _evaluate_args(data_root, output_dir, *extra):
    return [
        "--mode", "evaluate",
        "--data-root", str(data_root),
        "--output-dir", str(output_dir),
        "--num-workers", "0",
        "--eval-batch-size", "16",
        *extra,
    ]  # fmt: skip


def _assert_same(expected, actual, where=""):
    """Recursively compare nested containers of tensors for exact equality."""
    if isinstance(expected, torch.Tensor):
        assert torch.equal(expected, actual), where
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys(), where
        for key in expected:
            _assert_same(expected[key], actual[key], f"{where}/{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual), where
        for index, (left, right) in enumerate(zip(expected, actual)):
            _assert_same(left, right, f"{where}[{index}]")
    else:
        assert expected == actual, where


def _read(path):
    return json.loads(path.read_text())


def _without_timing(history_file):
    data = copy.deepcopy(history_file)
    for entry in data["history"]:
        for key in TIMING_KEYS:
            del entry[key]
    return data


def _interrupt_after(monkeypatch, file_name, epoch):
    """Stop the run as a closed runtime would, right after ``file_name`` is saved."""
    save = training.save_checkpoint

    def save_and_stop(path, checkpoint):
        save(path, checkpoint)
        if path.name == file_name and checkpoint["epoch"] == epoch:
            raise KeyboardInterrupt

    monkeypatch.setattr(training, "save_checkpoint", save_and_stop)
    return lambda: monkeypatch.setattr(training, "save_checkpoint", save)


@pytest.mark.parametrize("aggregation", AGGREGATORS)
def test_train_resume_evaluate(aggregation, fake_data, tmp_path, monkeypatch):
    data_root, manifest = fake_data
    options = ["--aggregation", aggregation, "--scheduler", "cosine", "--warmup-steps", "2"]
    full_run, resumed_run = tmp_path / "full", tmp_path / "resumed"

    # 1. Uninterrupted training.
    try:
        main(_train_args(data_root, full_run, *options))
    except NotImplementedError as exc:
        pytest.skip(str(exc))
    history = _read(full_run / "training_history.json")
    assert [entry["epoch"] for entry in history["history"]] == [1, 2]
    for entry in history["history"]:
        assert math.isfinite(entry["mean_train_loss"]) and entry["mean_train_loss"] > 0
        pairs = entry["training_pairs"]
        assert -1 <= pairs["different_places_similarity"] <= 1
        assert -1 <= pairs["same_place_similarity"] <= 1
        assert 0 <= pairs["different_places_above_margin"] <= 1
        assert entry["steps"] == STEPS_PER_EPOCH
        assert set(TIMING_KEYS) < set(entry)
        recalls = [entry["validation"][key] for key in RECALL_KEYS]
        assert recalls == sorted(recalls) and 0 <= recalls[0] and recalls[-1] <= 100
    last = load_checkpoint(full_run / "last.pt")
    best = load_checkpoint(full_run / "best.pt")
    assert last["epoch"] == EPOCHS
    assert best["epoch"] == last["best"]["epoch"] == history["best"]["epoch"]

    # 2. The same training, interrupted after the first epoch and resumed.
    restore = _interrupt_after(monkeypatch, "last.pt", 1)
    with pytest.raises(KeyboardInterrupt):
        main(_train_args(data_root, resumed_run, *options))
    restore()
    main(_train_args(data_root, resumed_run, *options, "--resume", str(resumed_run / "last.pt")))
    resumed = load_checkpoint(resumed_run / "last.pt")
    for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "best"):
        _assert_same(last[key], resumed[key], key)
    assert _without_timing(history) == _without_timing(_read(resumed_run / "training_history.json"))

    # 3. Full evaluation; the model is rebuilt from the checkpoint alone.
    main(_evaluate_args(data_root, full_run, "--checkpoint", str(full_run / "best.pt")))
    results = _read(full_run / "results.json")
    assert results["model_config"] == last["model_config"]
    assert results["model_config"]["aggregation"] == aggregation
    assert results["descriptor_dim"] == history["descriptor_dim"]
    assert results["source"]["epoch"] == best["epoch"]
    _check_benchmarks(results["datasets"], manifest["test_sets"])


def _check_benchmarks(datasets, expected_sets):
    assert set(datasets) == set(expected_sets)
    for name, expected in expected_sets.items():
        assert set(datasets[name]) == set(expected["queries"])
        for subset, counts in expected["queries"].items():
            metrics = datasets[name][subset]
            excluded = counts["queries_without_positives"]
            assert metrics["queries"] == counts["queries"], (name, subset)
            assert metrics["queries_without_positives"] == excluded, (name, subset)
            assert metrics["queries_evaluated"] == counts["queries"] - excluded, (name, subset)
            assert metrics["database_images"] == expected["database_images"], name


def test_interruption_between_best_and_last(fake_data, tmp_path, monkeypatch):
    """The epoch is repeated, and history and best epoch stay consistent."""
    data_root, _ = fake_data
    restore = _interrupt_after(monkeypatch, "best.pt", 1)
    # Epoch 1 always writes best.pt; the runtime stops before last.pt exists.
    with pytest.raises(KeyboardInterrupt):
        main(_train_args(data_root, tmp_path))
    restore()
    assert not (tmp_path / "last.pt").exists()
    main(_train_args(data_root, tmp_path))
    history = _read(tmp_path / "training_history.json")
    assert [entry["epoch"] for entry in history["history"]] == [1, 2]
    assert load_checkpoint(tmp_path / "best.pt")["epoch"] == history["best"]["epoch"]


def test_resume_from_an_older_checkpoint_drops_newer_epochs(fake_data, tmp_path):
    data_root, _ = fake_data
    main(_train_args(data_root, tmp_path, "--epochs", "1"))
    (tmp_path / "last.pt").rename(tmp_path / "epoch1.pt")
    main(_train_args(data_root, tmp_path, "--epochs", "3"))
    resume = ["--resume", str(tmp_path / "epoch1.pt")]
    main(_train_args(data_root, tmp_path, "--epochs", "2", *resume))
    history = _read(tmp_path / "training_history.json")
    assert [entry["epoch"] for entry in history["history"]] == [1, 2]
    assert history["best"]["epoch"] == load_checkpoint(tmp_path / "best.pt")["epoch"]


def test_resume_reports_every_changed_setting(fake_data, tmp_path, capsys):
    data_root, _ = fake_data
    main(_train_args(data_root, tmp_path, "--epochs", "1"))
    resume = ["--epochs", "1", "--resume", str(tmp_path / "last.pt")]
    with pytest.raises(ValueError) as error:
        main(
            _train_args(
                data_root, tmp_path, *resume,
                "--lr-head", "0.5", "--train-from", "layer3", "--augmentation", "none",
                "--split-seed", "1", "--val-max-places", "3",
            )
        )
    message = str(error.value)
    assert "--lr-head: checkpoint 0.0001, command line 0.5" in message
    for flag in ("--train-from", "--augmentation", "--split-seed", "--val-max-places"):
        assert flag in message
    assert "--lr-backbone" not in message and "--num-workers" not in message

    capsys.readouterr()
    main(_train_args(data_root, tmp_path, *resume, "--num-workers", "1"))
    output = capsys.readouterr().out
    assert "--num-workers changed from 0 to 1" in output
    assert "Nothing to do" in output

    with pytest.raises(FileExistsError, match="already contains a run"):
        main(_train_args(data_root, tmp_path))


def test_cosine_cannot_change_the_number_of_epochs(fake_data, tmp_path):
    data_root, _ = fake_data
    main(_train_args(data_root, tmp_path, "--scheduler", "cosine", "--epochs", "1"))
    with pytest.raises(ValueError, match="--epochs: checkpoint 1, command line 2"):
        main(
            _train_args(
                data_root, tmp_path, "--scheduler", "cosine", "--resume", str(tmp_path / "last.pt")
            )
        )


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--train-from", "none"], "Nothing to train"),
        (["--train-from", "layer4"], "beyond --crop-layer conv4"),
        (["--warmup-steps", "5"], "requires --scheduler cosine"),
        (["--eval-pretrained", "conv5"], "are for evaluation"),
        (["--min-images-per-place", "3"], "at least --images-per-place"),
    ],
)
def test_invalid_training_configurations(extra, message, fake_data, tmp_path):
    with pytest.raises(ValueError, match=message):
        main(_train_args(fake_data[0], tmp_path / "run", *extra))
    assert not (tmp_path / "run").exists()


class _Head(Aggregator):
    def __init__(self, in_channels):
        super().__init__(in_channels)
        self.scale = torch.nn.Parameter(torch.ones(in_channels))
        self.received = None

    @property
    def output_dim(self):
        return self.in_channels

    def init_from_features(self, features):
        self.received = features
        with torch.no_grad():
            self.scale.fill_(2.0)

    def forward(self, features):
        return features.mean(dim=(2, 3)) * self.scale


@pytest.mark.parametrize("optimizer", ["sgd", "adam", "adamw"])
def test_parameter_groups_and_learning_rates(optimizer, monkeypatch):
    monkeypatch.setitem(AGGREGATORS, "head", _Head)
    from models import VPRModel

    args = parse_args(
        ["--mode", "train", "--optimizer", optimizer, "--lr-backbone", "0.1", "--lr-head", "0.4",
         "--scheduler", "cosine", "--warmup-steps", "2"]
    )
    both = training.build_optimizer(VPRModel(train_from="layer3", aggregation="head"), args)
    assert [group["name"] for group in both.param_groups] == ["backbone", "head"]
    head_only = training.build_optimizer(VPRModel(train_from="none", aggregation="head"), args)
    assert [group["name"] for group in head_only.param_groups] == ["head"]
    backbone_only = training.build_optimizer(VPRModel(), args)
    assert [group["name"] for group in backbone_only.param_groups] == ["backbone"]

    scheduler = training.build_scheduler(both, args, total_steps=6)
    rates = []
    for _ in range(6):
        rates.append([group["lr"] for group in both.param_groups])
        both.step()
        scheduler.step()
    factors = [0.5, 1.0, 1.0, *(0.5 * (1 + math.cos(math.pi * k / 4)) for k in (1, 2, 3))]
    assert rates == [pytest.approx([0.1 * f, 0.4 * f]) for f in factors]
    assert both.param_groups[0]["lr"] == pytest.approx(0)


def test_aggregator_initialization_uses_training_images_once(fake_data, tmp_path, monkeypatch):
    monkeypatch.setitem(AGGREGATORS, "head", _Head)
    calls = []
    original = _Head.init_from_features

    def record(self, features):
        calls.append(features)
        original(self, features)

    monkeypatch.setattr(_Head, "init_from_features", record)
    options = ["--aggregation", "head", "--epochs", "1", "--lr-head", "1e-9"]
    main(_train_args(fake_data[0], tmp_path, *options))
    assert len(calls) == 1
    assert calls[0].ndim == 2 and calls[0].shape[1] == 256 and calls[0].dtype == torch.float32
    state = load_checkpoint(tmp_path / "last.pt")["model_state_dict"]
    assert torch.allclose(state["aggregator.scale"], torch.full((256,), 2.0), atol=1e-6)
    options[options.index("1")] = "2"
    main(_train_args(fake_data[0], tmp_path, *options, "--resume", str(tmp_path / "last.pt")))
    assert len(calls) == 1


class _CountingHead(_Head):
    """Report the number of forward passes since the model was built."""

    passes = 0

    def forward(self, features):
        self.passes += 1
        return super().forward(features)

    def epoch_stats(self):
        return {"passes": self.passes, "scale": self.scale.mean().item()}


def test_aggregator_stats_are_saved_at_every_epoch(fake_data, tmp_path, monkeypatch):
    monkeypatch.setitem(AGGREGATORS, "counting", _CountingHead)
    options = ["--aggregation", "counting"]
    # One epoch per run: the resumed run starts counting from zero again.
    main(_train_args(fake_data[0], tmp_path, *options, "--epochs", "1"))
    resume = ["--resume", str(tmp_path / "last.pt")]
    main(_train_args(fake_data[0], tmp_path, *options, "--epochs", "2", *resume))
    history = _read(tmp_path / "training_history.json")["history"]
    assert [entry["epoch"] for entry in history] == [1, 2]
    for entry in history:
        assert set(entry["aggregator_stats"]) == {"passes", "scale"}
        # The passes of the validation are not included.
        assert entry["aggregator_stats"]["passes"] == STEPS_PER_EPOCH
        assert math.isfinite(entry["aggregator_stats"]["scale"])


def test_aggregator_without_stats_leaves_the_history_unchanged(fake_data, tmp_path, capsys):
    assert AGGREGATORS["gap"](8).epoch_stats() == {}
    main(_train_args(fake_data[0], tmp_path, "--epochs", "1"))
    assert "aggregator_stats" not in _read(tmp_path / "training_history.json")["history"][0]
    assert "Aggregator:" not in capsys.readouterr().out


def test_validation_reports_excluded_queries(fake_data, tmp_path, capsys):
    """Images of the scattered place have no positive, in validation as in the test sets."""
    data_root, manifest = fake_data
    args = parse_args(_train_args(data_root, tmp_path))
    places, _ = training.load_places(args)
    special = manifest["gsv_xs"]["special_places"]
    model = training.VPRModel()
    metrics = evaluation.evaluate_validation(
        model, places, special["scattered"] + special["chain"], torch.device("cpu"), args
    )
    assert metrics["queries"] == 4
    assert metrics["queries_without_positives"] == 1
    assert "1 excluded without positives" in evaluation.format_metrics(metrics)
    capsys.readouterr()
    main(_train_args(data_root, tmp_path, "--epochs", "1"))
    assert "excluded without positives" in capsys.readouterr().out.split("Validation: ")[1]


def test_pretrained_evaluation(fake_data, tmp_path):
    data_root, manifest = fake_data
    main(_evaluate_args(data_root, tmp_path, "--eval-pretrained", "both"))
    for crop_layer, dimension in (("conv4", 256), ("conv5", 512)):
        results = _read(tmp_path / f"gap_{crop_layer}" / "results.json")
        assert results["descriptor_dim"] == dimension
        assert results["model_config"]["crop_layer"] == crop_layer
        assert results["model_config"]["aggregation"] == "gap"
        assert results["model_config"]["backbone"] == "resnet18"
        _check_benchmarks(results["datasets"], manifest["test_sets"])


def test_results_are_saved_after_each_test_set(fake_data, tmp_path, monkeypatch):
    data_root, manifest = fake_data
    path = tmp_path / "gap_conv5" / "results.json"
    original = evaluation.recall_at_n

    def fail_on_svox(database, queries, database_paths, *rest, **kwargs):
        if "svox" in str(database_paths[0]):
            assert set(_read(path)["datasets"]) == {"SF-XS", "Tokyo-XS"}
            raise RuntimeError("interrupted")
        return original(database, queries, database_paths, *rest, **kwargs)

    monkeypatch.setattr(evaluation, "recall_at_n", fail_on_svox)
    pretrained = ["--eval-pretrained", "conv5"]
    with pytest.raises(RuntimeError, match="interrupted"):
        main(_evaluate_args(data_root, tmp_path, *pretrained))
    assert set(_read(path)["datasets"]) == {"SF-XS", "Tokyo-XS"}

    # Only the missing test set is evaluated; the previous results are kept.
    monkeypatch.setattr(evaluation, "recall_at_n", original)
    main(_evaluate_args(data_root, tmp_path, *pretrained, "--eval-datasets", "svox"))
    _check_benchmarks(_read(path)["datasets"], manifest["test_sets"])


def test_results_of_other_weights_are_replaced(fake_data, tmp_path):
    data_root, _ = fake_data
    main(_train_args(data_root, tmp_path, "--epochs", "1"))
    checkpoint = ["--checkpoint", str(tmp_path / "last.pt")]
    main(_evaluate_args(data_root, tmp_path, *checkpoint, "--eval-datasets", "sf_xs"))
    main(_train_args(data_root, tmp_path, "--resume", str(tmp_path / "last.pt")))
    main(_evaluate_args(data_root, tmp_path, *checkpoint, "--eval-datasets", "tokyo_xs"))
    results = _read(tmp_path / "results.json")
    assert set(results["datasets"]) == {"Tokyo-XS"}
    assert results["source"]["epoch"] == 2


def test_evaluation_needs_one_model(fake_data, tmp_path):
    for extra in ([], ["--checkpoint", "x.pt", "--eval-pretrained", "conv5"]):
        with pytest.raises(ValueError, match="either --checkpoint or --eval-pretrained"):
            main(_evaluate_args(fake_data[0], tmp_path, *extra))
