"""Dataset statistics for GSV-XS and the test sets.

Reads only filenames (no image is opened), prints a summary and writes it to a
JSON file. Positives use the same rule as the evaluation: a database image
within ``--positive-dist-threshold`` metres (UTM, inclusive) of the query.

Usage:
    python scripts/dataset_stats.py --data-root /content/data \
        --output /content/drive/MyDrive/VPR-AML/results/dataset_stats.json
"""

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from datasets.test_dataset import benchmark_sets, coordinates_from_paths  # noqa: E402
from datasets.train_dataset import place_id_from_path  # noqa: E402
from datasets.transforms import IMAGE_SUFFIXES  # noqa: E402

GSV_TRAIN_DIR = Path("gsv_xs/train")
EXAMPLE_FILENAMES = 3
PRINTED_ZONES = 10


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Print and save statistics of GSV-XS and the test sets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--min-images-per-place", type=int, default=4)
    parser.add_argument("--positive-dist-threshold", type=float, default=25.0)
    parser.add_argument("--output", type=Path, default=Path("dataset_stats.json"))
    return parser.parse_args(argv)


def _images(folder):
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _utm_zones(paths):
    zones = Counter()
    for path in paths:
        fields = path.name.split("@")
        zones[f"{fields[3]}{fields[4]}" if len(fields) > 4 else "unknown"] += 1
    return dict(sorted(zones.items()))


def format_zones(zones, limit=PRINTED_ZONES):
    """Return the ``limit`` most frequent zone values and the number of distinct values.

    The JSON output keeps every value; only the printed summary is shortened.
    """
    ranked = sorted(zones.items(), key=lambda item: (-item[1], item[0]))
    shown = ", ".join(f"{zone}: {count}" for zone, count in ranked[:limit])
    if len(ranked) > limit:
        shown += f", ... ({len(ranked)} distinct values in total)"
    else:
        shown += f" ({len(ranked)} distinct values)"
    return shown


def _city(place_id):
    return place_id.split("_", 1)[1] if "_" in place_id else "unknown"


def gsv_stats(data_root, min_images_per_place, threshold):
    folder = data_root / GSV_TRAIN_DIR
    paths = _images(folder)
    if not paths:
        return None
    places = defaultdict(list)
    for path in paths:
        places[place_id_from_path(path)].append(path)

    counts = [len(place_paths) for place_paths in places.values()]
    eligible = {pid: p for pid, p in places.items() if len(p) >= min_images_per_place}
    discarded = {pid: p for pid, p in places.items() if len(p) < min_images_per_place}

    cities = defaultdict(lambda: {"places": 0, "images": 0, "eligible_places": 0})
    for place_id, place_paths in places.items():
        city = cities[_city(place_id)]
        city["places"] += 1
        city["images"] += len(place_paths)
        city["eligible_places"] += int(place_id in eligible)

    # Distinct places whose centroids lie within the positive threshold: they
    # show the same scene, so a split by place ID alone would not separate them.
    centroids = np.array(
        [coordinates_from_paths(place_paths).mean(axis=0) for place_paths in places.values()]
    )
    close_places = 0
    min_distance = None
    if len(centroids) > 1:
        neighbors = NearestNeighbors(n_neighbors=2).fit(centroids)
        distances, _ = neighbors.kneighbors(centroids)
        nearest = distances[:, 1]
        close_places = int((nearest <= threshold).sum())
        min_distance = round(float(nearest.min()), 2)

    return {
        "folder": str(folder),
        "images": len(paths),
        "places": len(places),
        "images_per_place": {
            "min": min(counts),
            "max": max(counts),
            "mean": round(statistics.mean(counts), 2),
            "median": statistics.median(counts),
            "histogram": {str(n): c for n, c in sorted(Counter(counts).items())},
        },
        "cities": dict(sorted(cities.items())),
        "min_images_per_place": min_images_per_place,
        "eligible_places": len(eligible),
        "eligible_images": sum(len(p) for p in eligible.values()),
        "discarded_places": len(discarded),
        "discarded_images": sum(len(p) for p in discarded.values()),
        "places_with_another_place_within_threshold": close_places,
        "min_distance_between_places_m": min_distance,
        "utm_zones": _utm_zones(paths),
        "example_filenames": [path.name for path in paths[:EXAMPLE_FILENAMES]],
    }


def _positives(database_xy, query_xy, threshold):
    neighbors = NearestNeighbors().fit(database_xy)
    return neighbors.radius_neighbors(query_xy, radius=threshold, return_distance=False)


def benchmark_stats(data_root, threshold):
    results, missing = {}, []
    for dataset_name, database_folder, query_sets in benchmark_sets(data_root):
        database_paths = _images(database_folder) if database_folder.is_dir() else []
        if not database_paths:
            missing.append(str(database_folder))
            continue
        database_xy = coordinates_from_paths(database_paths)
        entry = {
            "database_folder": str(database_folder),
            "database_images": len(database_paths),
            "utm_zones": _utm_zones(database_paths),
            "example_filenames": [p.name for p in database_paths[:EXAMPLE_FILENAMES]],
            "queries": {},
        }
        for subset_name, query_folder in query_sets:
            query_paths = _images(query_folder) if query_folder.is_dir() else []
            if not query_paths:
                missing.append(str(query_folder))
                continue
            positives = _positives(database_xy, coordinates_from_paths(query_paths), threshold)
            positive_counts = [len(p) for p in positives]
            without = sum(count == 0 for count in positive_counts)
            entry["queries"][subset_name] = {
                "folder": str(query_folder),
                "queries": len(query_paths),
                "queries_without_positives": without,
                "queries_without_positives_pct": round(100 * without / len(query_paths), 2),
                "positives_per_query_mean": round(float(np.mean(positive_counts)), 2),
                "utm_zones": _utm_zones(query_paths),
            }
        results[dataset_name] = entry
    return results, missing


def collect(data_root, min_images_per_place=4, threshold=25.0):
    data_root = Path(data_root)
    gsv = gsv_stats(data_root, min_images_per_place, threshold)
    test_sets, missing = benchmark_stats(data_root, threshold)
    if gsv is None:
        missing.insert(0, str(data_root / GSV_TRAIN_DIR))
    return {
        "data_root": str(data_root),
        "positive_dist_threshold_m": threshold,
        "gsv_xs": gsv,
        "test_sets": test_sets,
        "missing_folders": missing,
    }


def print_summary(stats):
    gsv = stats["gsv_xs"]
    if gsv is not None:
        ipp = gsv["images_per_place"]
        print(f"GSV-XS ({gsv['folder']})")
        print(f"  {gsv['places']} places, {gsv['images']} images")
        print(
            f"  images per place: min {ipp['min']}, max {ipp['max']}, "
            f"mean {ipp['mean']}, median {ipp['median']}"
        )
        print(f"  histogram (images: places): {ipp['histogram']}")
        print(
            f"  with --min-images-per-place {gsv['min_images_per_place']}: "
            f"{gsv['eligible_places']} places / {gsv['eligible_images']} images kept, "
            f"{gsv['discarded_places']} places / {gsv['discarded_images']} images discarded"
        )
        print(f"  cities: {len(gsv['cities'])}")
        for city, values in gsv["cities"].items():
            print(f"    {city}: {values['places']} places, {values['images']} images")
        print(
            f"  places with another place within {stats['positive_dist_threshold_m']} m: "
            f"{gsv['places_with_another_place_within_threshold']} "
            f"(min distance {gsv['min_distance_between_places_m']} m)"
        )
        print(f"  UTM zones: {format_zones(gsv['utm_zones'])}")
    for name, entry in stats["test_sets"].items():
        print(f"{name}: {entry['database_images']} database images")
        print(f"  UTM zones: {format_zones(entry['utm_zones'])}")
        for subset, values in entry["queries"].items():
            print(
                f"  {subset}: {values['queries']} queries, "
                f"{values['queries_without_positives']} without positives "
                f"({values['queries_without_positives_pct']}%), "
                f"{values['positives_per_query_mean']} positives per query on average"
            )
    if stats["missing_folders"]:
        print("Missing or empty folders:")
        for folder in stats["missing_folders"]:
            print(f"  {folder}")


def main(argv=None):
    args = parse_args(argv)
    stats = collect(args.data_root, args.min_images_per_place, args.positive_dist_threshold)
    print_summary(stats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(stats, indent=2) + "\n")
    temporary_path.replace(args.output)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
