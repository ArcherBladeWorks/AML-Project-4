"""Spatially disjoint GSV-XS split and validation retrieval set.

Every random choice depends only on ``split_seed``, so that runs with a
different training seed share the same split and the same validation queries.
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from datasets.test_dataset import coordinates_from_paths

LARGE_GROUP_FRACTION = 0.01
# Independent random streams derived from the split seed.
_SPLIT_STREAM, _QUERY_STREAM, _SUBSET_STREAM = range(3)


def utm_zones_from_paths(paths):
    """Return the UTM zone of each GSV-XS image, e.g. ``33T``.

    Valid for GSV-XS only: SVOX filenames hold other metadata in these fields.
    """
    zones = []
    for path in paths:
        fields = Path(path).name.split("@")
        if (
            len(fields) < 5
            or not (fields[3].isdigit() and 1 <= int(fields[3]) <= 60)
            or not (len(fields[4]) == 1 and fields[4].isalpha())
        ):
            raise ValueError(f"Cannot read the UTM zone from filename: {path}")
        zones.append(f"{int(fields[3])}{fields[4]}")
    return np.asarray(zones)


def group_places(places, threshold):
    """Group places linked by images at most ``threshold`` metres apart.

    Two places are linked when at least one image of the first and one image
    of the second lie within the threshold in the same UTM zone. Groups are
    the connected components, so linked places can form chains. Places and
    groups are returned in sorted order.
    """
    place_ids = sorted(places)
    paths = [path for place_id in place_ids for path in places[place_id]]
    owner = np.repeat(np.arange(len(place_ids)), [len(places[p]) for p in place_ids])
    coordinates = coordinates_from_paths(paths)
    zones = utm_zones_from_paths(paths)

    links = [np.empty((0, 2), dtype=np.int64)]
    for zone in np.unique(zones):
        members = np.flatnonzero(zones == zone)
        pairs = cKDTree(coordinates[members]).query_pairs(threshold, output_type="ndarray")
        pairs = owner[members[pairs]]
        links.append(np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0))
    links = np.concatenate(links)
    _, labels = connected_components(
        coo_matrix(
            (np.ones(len(links)), (links[:, 0], links[:, 1])),
            shape=(len(place_ids), len(place_ids)),
        ),
        directed=False,
    )
    groups = {}
    for place_id, label in zip(place_ids, labels):
        groups.setdefault(label, []).append(place_id)
    return sorted(groups.values())


@dataclass
class PlaceSplit:
    training_ids: list
    validation_ids: list
    hash: str
    summary: dict


def split_places(places, val_fraction, split_seed, threshold):
    """Assign whole groups of places to training or validation.

    Groups are visited in random order and go to validation as long as they fit
    in the target number of places; all the others go to training.
    """
    groups = group_places(places, threshold)
    target = max(1, round(len(places) * val_fraction))
    rng = np.random.default_rng([split_seed, _SPLIT_STREAM])
    validation_ids = []
    for index in rng.permutation(len(groups)):
        if len(validation_ids) + len(groups[index]) <= target:
            validation_ids.extend(groups[index])
    validation_ids.sort()
    in_validation = set(validation_ids)
    training_ids = sorted(place_id for place_id in places if place_id not in in_validation)
    if not validation_ids or not training_ids:
        raise ValueError(
            "The spatial split left training or validation without places; change --val-fraction."
        )

    payload = json.dumps(
        {"train": training_ids, "validation": validation_ids}, separators=(",", ":")
    )
    sizes = Counter(len(group) for group in groups)
    images = {
        "training": sum(len(places[place_id]) for place_id in training_ids),
        "validation": sum(len(places[place_id]) for place_id in validation_ids),
    }
    total_images = sum(images.values())
    summary = {
        "split_seed": split_seed,
        "val_fraction": val_fraction,
        "distance_threshold_m": threshold,
        "groups": len(groups),
        "groups_with_several_places": sum(n for size, n in sizes.items() if size > 1),
        "places_in_groups_with_several_places": sum(
            size * n for size, n in sizes.items() if size > 1
        ),
        "largest_group_places": max(sizes),
        "largest_group_pct": round(100 * max(sizes) / len(places), 3),
    }
    for name, ids in (("training", training_ids), ("validation", validation_ids)):
        summary[f"{name}_places"] = len(ids)
        summary[f"{name}_places_pct"] = round(100 * len(ids) / len(places), 2)
        summary[f"{name}_images"] = images[name]
        summary[f"{name}_images_pct"] = round(100 * images[name] / total_images, 2)
    return PlaceSplit(
        training_ids, validation_ids, hashlib.sha256(payload.encode()).hexdigest(), summary
    )


def print_split(split):
    s = split.summary
    print(
        f"GSV-XS split (split seed {s['split_seed']}): "
        f"{s['training_places']} training places ({s['training_places_pct']}%), "
        f"{s['training_images']} images ({s['training_images_pct']}%); "
        f"{s['validation_places']} validation places ({s['validation_places_pct']}%), "
        f"{s['validation_images']} images ({s['validation_images_pct']}%)"
    )
    print(
        f"Groups of places within {s['distance_threshold_m']} m: {s['groups']} "
        f"({s['groups_with_several_places']} with several places); largest group: "
        f"{s['largest_group_places']} places ({s['largest_group_pct']}%)"
    )
    if s["largest_group_pct"] > 100 * LARGE_GROUP_FRACTION:
        print(
            f"WARNING: the largest group holds more than {LARGE_GROUP_FRACTION:.0%} of the places"
        )
    print(f"Split hash: {split.hash}")


def validation_sets(places, validation_ids, split_seed, max_places=None):
    """Return ``(database_paths, query_paths)`` for the validation retrieval.

    One image per place is the query, all the others form the database.
    ``max_places`` keeps a fixed subset of places; smaller subsets are
    contained in larger ones, and the query of a place does not change.
    """
    validation_ids = sorted(validation_ids)
    query_rng = np.random.default_rng([split_seed, _QUERY_STREAM])
    query_indices = [int(query_rng.integers(len(places[p]))) for p in validation_ids]
    kept = range(len(validation_ids))
    if max_places is not None and max_places < len(validation_ids):
        subset_rng = np.random.default_rng([split_seed, _SUBSET_STREAM])
        kept = sorted(subset_rng.permutation(len(validation_ids))[:max_places].tolist())
    database_paths, query_paths = [], []
    for index in kept:
        for image_index, path in enumerate(places[validation_ids[index]]):
            (query_paths if image_index == query_indices[index] else database_paths).append(path)
    return database_paths, query_paths
