"""Check that the commands built by the Colab helper are accepted by main.py."""

import importlib.util
import json
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "colab_runner", REPO_DIR / "scripts" / "colab_runner.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.launches = []
    monkeypatch.setattr(
        module,
        "_launch",
        lambda run_dir, mode, cli, resolved, log: module.launches.append((run_dir, resolved)),
    )
    return module


def test_train_command(runner, fake_data, tmp_path):
    extra = """--epochs 6 --train-from layer3 --optimizer adamw --agg-config '{"p": 3}'"""
    runner.train(tmp_path, "gem", "gem_l3_lr3e-4_s42", extra, data_dir=fake_data[0])
    ((run_dir, resolved),) = runner.launches
    assert run_dir == tmp_path / "runs/gem/gem_l3_lr3e-4_s42"
    assert resolved["output_dir"] == str(run_dir)
    assert resolved["aggregation"] == "gem"
    assert resolved["backbone"] == "resnet18"
    assert resolved["agg_config"] == {"p": 3}
    assert resolved["resume"] is None

    run_dir.mkdir(parents=True)
    (run_dir / "last.pt").touch()
    (run_dir / "training_history.json").write_text(json.dumps({"history": [{"epoch": 2}]}))
    runner.train(tmp_path, "gem", "gem_l3_lr3e-4_s42", extra, data_dir=fake_data[0])
    assert runner.launches[-1][1]["resume"] == str(run_dir / "last.pt")


def test_managed_arguments_are_rejected(runner, fake_data, tmp_path):
    with pytest.raises(ValueError, match="--aggregation is set by the notebook"):
        runner.train(
            tmp_path, "gap", "gap_all_test_s42", "--aggregation gem", data_dir=fake_data[0]
        )


def test_pretrained_results_folders(runner, fake_data, tmp_path):
    runner.evaluate_pretrained(tmp_path, "both", data_dir=fake_data[0])
    assert [run_dir for run_dir, _ in runner.launches] == [
        tmp_path / "runs/pretrained/gap_conv4",
        tmp_path / "runs/pretrained/gap_conv5",
    ]
    for run_dir, resolved in runner.launches:
        main_output = Path(resolved["output_dir"]) / f"gap_{resolved['eval_pretrained']}"
        assert main_output == run_dir


def test_evaluation_requires_only_the_selected_datasets(runner, fake_data, tmp_path):
    checkpoint = tmp_path / "runs/gap/run/best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "sf_xs").symlink_to(fake_data[0] / "sf_xs")
    runner.evaluate(tmp_path, "gap/run/best.pt", "--eval-datasets sf_xs", data_dir=data_dir)
    assert runner.launches[-1][1]["eval_datasets"] == ["sf_xs"]
    with pytest.raises(FileNotFoundError, match="tokyo_xs"):
        runner.evaluate(tmp_path, "gap/run/best.pt", data_dir=data_dir)
