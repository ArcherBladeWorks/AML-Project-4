"""Unit tests for scripts/profile_models.py."""

import json

from scripts.profile_models import (
    format_cost_table_latex,
    format_cost_table_markdown,
    main,
)


def test_profile_presets_and_tables(tmp_path):
    out_json = tmp_path / "profile.json"
    out_tex = tmp_path / "costs.tex"

    profiles = main(
        [
            "--preset",
            "pretrained_gap_conv5",
            "netvlad_conv4",
            "--batch-sizes",
            "1",
            "4",
            "--warmup",
            "1",
            "--repeats",
            "2",
            "--knn-queries",
            "3",
            "--device",
            "cpu",
            "--output",
            str(out_json),
            "--latex-out",
            str(out_tex),
        ]
    )

    assert len(profiles) == 2
    assert out_json.is_file()
    assert out_tex.is_file()

    payload = json.loads(out_json.read_text())
    assert len(payload["models"]) == 2
    assert payload["torch_version"]

    by_name = {m["name"]: m for m in payload["models"]}
    gap = by_name["pretrained_gap_conv5"]
    netvlad = by_name["netvlad_conv4"]

    assert gap["descriptor_dim"] == 512
    assert gap["bytes_per_descriptor_fp32"] == 512 * 4
    assert gap["trainable_params"] == 0

    assert netvlad["descriptor_dim"] == 16384
    assert netvlad["bytes_per_descriptor_fp32"] == 16384 * 4
    assert netvlad["trainable_params"] > 0

    assert set(gap["database_memory"]) == {"sf_xs", "tokyo_xs", "svox"}
    assert "batch_1" in gap["extraction_latency"]
    assert "batch_4" in gap["extraction_latency"]
    assert gap["knn_search_latency"]["largest_db"] == "sf_xs"
    assert gap["knn_search_latency"]["k"] == 20

    md = format_cost_table_markdown(profiles)
    tex = format_cost_table_latex(profiles)
    assert "pretrained_gap_conv5" in md
    assert "netvlad_conv4" in md
    assert r"\begin{tabular}" in tex
