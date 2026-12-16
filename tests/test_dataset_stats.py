"""Check scripts/dataset_stats.py against the statistics of the synthetic dataset."""

import json
import subprocess
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
SCRIPT = REPO_DIR / "scripts" / "dataset_stats.py"


def test_dataset_stats_matches_manifest(fake_data, tmp_path):
    data_root, manifest = fake_data
    output = tmp_path / "stats.json"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--data-root", str(data_root), "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    stats = json.loads(output.read_text())
    assert stats["missing_folders"] == []

    gsv, expected_gsv = stats["gsv_xs"], manifest["gsv_xs"]
    for key in (
        "places",
        "images",
        "min_images_per_place",
        "eligible_places",
        "eligible_images",
        "discarded_places",
        "discarded_images",
        "places_with_another_place_within_threshold",
    ):
        assert gsv[key] == expected_gsv[key], key
    assert gsv["images_per_place"]["histogram"] == expected_gsv["images_per_place_histogram"]
    for city, values in expected_gsv["cities"].items():
        assert gsv["cities"][city]["places"] == values["places"], city
        assert gsv["cities"][city]["images"] == values["images"], city

    assert set(stats["test_sets"]) == set(manifest["test_sets"])
    for name, expected in manifest["test_sets"].items():
        entry = stats["test_sets"][name]
        assert entry["database_images"] == expected["database_images"], name
        assert len(entry["utm_zones"]) == 1, name
        for subset, expected_queries in expected["queries"].items():
            values = entry["queries"][subset]
            assert values["queries"] == expected_queries["queries"], (name, subset)
            assert (
                values["queries_without_positives"]
                == expected_queries["queries_without_positives"]
            ), (name, subset)


def test_dataset_stats_reports_missing_folders(tmp_path):
    output = tmp_path / "stats.json"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--data-root", str(tmp_path / "empty"), "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    stats = json.loads(output.read_text())
    assert stats["gsv_xs"] is None
    assert stats["test_sets"] == {}
    # GSV-XS plus the three databases; query folders of a missing database are not listed.
    assert len(stats["missing_folders"]) == 4
