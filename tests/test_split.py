"""Spatial split and validation retrieval set."""

import numpy as np
import pytest

from datasets.split import group_places, split_places, utm_zones_from_paths, validation_sets
from datasets.test_dataset import coordinates_from_paths
from datasets.train_dataset import group_gsv_images
from parser import parse_args
from training import load_places

THRESHOLD = 25.0


@pytest.fixture(scope="module")
def places(fake_data):
    return group_gsv_images(fake_data[0] / "gsv_xs/train", 4)


def _paths(places, place_ids):
    return [path for place_id in place_ids for path in places[place_id]]


def test_groups_follow_chains_and_respect_utm_zones(places, fake_data):
    special = fake_data[1]["gsv_xs"]["special_places"]
    groups = group_places(places, THRESHOLD)
    assert sorted(p for group in groups for p in group) == sorted(places)
    assert [g for g in groups if len(g) > 1] == sorted([special["chain"], special["pair"]])
    assert special["other_zone"] in groups


def test_groups_link_the_threshold_but_not_beyond():
    def place(easting):
        return [f"@{easting:.2f}@4000000.00@33@T@0@0@p@0@0@0@0@0@201901@x@.jpg"]

    assert len(group_places({"a": place(300000), "b": place(300025)}, THRESHOLD)) == 1
    assert len(group_places({"a": place(300000), "b": place(300025.5)}, THRESHOLD)) == 2


@pytest.mark.parametrize("split_seed", range(8))
def test_no_validation_image_is_close_to_a_training_image(places, split_seed):
    split = split_places(places, 0.4, split_seed, THRESHOLD)
    training, validation = _paths(places, split.training_ids), _paths(places, split.validation_ids)
    assert not set(split.training_ids) & set(split.validation_ids)
    assert set(split.training_ids) | set(split.validation_ids) == set(places)
    distances = np.linalg.norm(
        coordinates_from_paths(validation)[:, None] - coordinates_from_paths(training)[None],
        axis=2,
    )
    same_zone = utm_zones_from_paths(validation)[:, None] == utm_zones_from_paths(training)[None]
    assert distances[same_zone].min() > THRESHOLD


def test_split_size_and_summary(places):
    split = split_places(places, 0.1, 42, THRESHOLD)
    summary = split.summary
    assert len(split.validation_ids) == round(0.1 * len(places)) == summary["validation_places"]
    assert summary["groups"] == len(places) - 3
    assert summary["largest_group_places"] == 3
    assert summary["training_images"] + summary["validation_images"] == sum(map(len, places.values()))
    assert summary["training_places_pct"] + summary["validation_places_pct"] == pytest.approx(100)


def _load(fake_data, *extra):
    return load_places(
        parse_args(
            ["--mode", "train", "--train-dir", str(fake_data[0] / "gsv_xs/train"),
             "--batch-size", "4", *extra]
        )
    )


def test_split_depends_on_the_split_seed_only(fake_data, capsys):
    places, reference = _load(fake_data, "--seed", "1")
    assert "WARNING: the largest group holds more than 1%" in capsys.readouterr().out
    _, other_seed = _load(fake_data, "--seed", "2")
    _, subset = _load(fake_data, "--val-max-places", "2")
    _, other_split = _load(fake_data, "--split-seed", "7")
    assert reference == other_seed == subset
    assert reference.hash != other_split.hash
    assert reference.summary["discarded_places"] == 3


def test_validation_sets(places):
    ids = split_places(places, 0.4, 42, THRESHOLD).validation_ids
    database, queries = validation_sets(places, ids, 42)
    assert len(queries) == len(ids)
    assert sorted(database + queries) == sorted(_paths(places, ids))
    assert validation_sets(places, ids, 42) == (database, queries)
    assert validation_sets(places, ids, 43)[1] != queries

    small_database, small_queries = validation_sets(places, ids, 42, max_places=3)
    _, medium_queries = validation_sets(places, ids, 42, max_places=6)
    assert len(small_queries) == 3
    assert set(small_queries) < set(medium_queries) < set(queries)
    owners = {path.name.split("@")[-2] for path in small_queries}
    assert {path.name.split("@")[-2] for path in small_database} == owners
    assert validation_sets(places, ids, 42, max_places=1000) == (database, queries)


def test_svox_names_have_no_utm_zone():
    for name in (
        "@0618720.40@5735120.90@201205@gO9adT8A45MefR8F_SEBOQ@B@.jpg",
        "@0619585.07@5734984.58@20150203_092043@.jpg",
    ):
        with pytest.raises(ValueError, match="UTM zone"):
            utm_zones_from_paths([name])
        assert coordinates_from_paths([name]).shape == (1, 2)
