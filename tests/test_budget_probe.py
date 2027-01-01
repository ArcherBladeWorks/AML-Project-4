"""CPU test for scripts/budget_probe.py on the synthetic mini-dataset."""

import json

from scripts.budget_probe import main


def test_budget_probe_on_fake_data(fake_data, tmp_path):
    data_root, _ = fake_data
    out_dir = tmp_path / "budget_probe"

    payload = main(
        [
            "--train-dir",
            str(data_root / "gsv_xs" / "train"),
            "--output-dir",
            str(out_dir),
            "--batch-sizes",
            "4",
            "8",
            "--val-fraction",
            "0.2",
            "--warmup-steps",
            "1",
            "--measure-steps",
            "2",
            "--val-max-places",
            "all",
            "4",
            "--eval-batch-size",
            "16",
            "--num-workers",
            "0",
            "--augmentation",
            "none",
            "--bootstrap-samples",
            "50",
            "--device",
            "cpu",
            "--no-pretrained",
        ]
    )

    budget_path = out_dir / "budget.json"
    assert budget_path.is_file()
    saved = json.loads(budget_path.read_text())

    assert saved["environment"]["cpu_count"] >= 1
    assert saved["environment"]["torch_version"]
    assert saved["split"]["hash"]

    # Implemented aggregations run; unimplemented placeholders are skipped.
    train_probe = saved["training_probe"]
    assert train_probe["gap"]["batch_4"]["status"] == "ok"
    assert train_probe["gap"]["batch_8"]["status"] == "ok"
    assert train_probe["gap"]["batch_4"]["mean_step_s"] > 0.0
    assert 0.0 <= train_probe["gap"]["batch_4"]["data_wait_fraction"] <= 1.0

    for agg_name in ("gem", "netvlad", "salad"):
        assert train_probe[agg_name]["batch_4"]["status"] in {"ok", "skipped"}

    # Validation timing and bootstrap noise recorded for each requested subset.
    val_probe = saved["validation_probe"]
    assert set(val_probe) == {"all", "4"}
    for label in ("all", "4"):
        entry = val_probe[label]
        assert entry["total_seconds"] > 0.0
        assert entry["metrics"]["queries_evaluated"] > 0
        assert len(entry["r1_outcomes"]) == entry["metrics"]["queries_evaluated"]
        boot = entry["bootstrap"]
        assert boot["bootstrap_samples"] == 50
        assert boot["bootstrap_r1_std"] >= 0.0
        assert boot["tie_threshold_2std"] == 2.0 * boot["bootstrap_r1_std"]
        assert payload["validation_probe"][label]["metrics"] == entry["metrics"]
