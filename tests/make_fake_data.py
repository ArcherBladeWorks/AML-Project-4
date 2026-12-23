"""Generate a small synthetic dataset with the same layout as ``data/``.

Images are tiny random-noise JPEGs; only the folder structure and the
filenames matter. Filenames follow the project format

    @UTM_east@UTM_north@zone@letter@lat@lon@pano@tile@heading@pitch@roll@height@timestamp@note@.jpg

with ``note`` holding the place ID (e.g. ``0001_Rome``) for GSV-XS and left
empty for the test sets. Coordinates are rounded to two decimals before being
written, and the expected statistics are computed from the rounded values and
stored in ``manifest.json`` next to the data.

Usage:
    python tests/make_fake_data.py            # writes tests/fake_data/
    python tests/make_fake_data.py --out DIR --seed 0
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_OUT = Path(__file__).resolve().parent / "fake_data"
IMAGE_SIZE = (64, 48)
MANIFEST_NAME = "manifest.json"
POSITIVE_DIST_THRESHOLD = 25.0
MIN_IMAGES_PER_PLACE = 4

# name, UTM zone number, zone letter, base easting, base northing, lat, lon
GSV_CITIES = (
    ("Rome", 33, "T", 291000.0, 4640000.0, 41.90, 12.50),
    ("Milan", 32, "T", 514000.0, 5034000.0, 45.46, 9.19),
    ("Paris", 31, "U", 452000.0, 5411000.0, 48.86, 2.35),
    ("Madrid", 30, "T", 440000.0, 4474000.0, 40.42, -3.70),
)
ELIGIBLE_PLACES_PER_CITY = 10
# Places below MIN_IMAGES_PER_PLACE, discarded by the default training filter.
SMALL_PLACES = (("Rome", 2), ("Milan", 3), ("Paris", 3))
# Eligible places at fixed positions: (label, city, easting, northing, image spread).
# "chain" and "pair" hold places linked by images within 25 m; "other_zone" has the
# coordinates of the chain in a different UTM zone; the images of "scattered" are
# too far apart to be positives of each other.
SPECIAL_PLACES = (
    ("chain", "Rome", 291000.0, 4645000.0, 0.0),
    ("chain", "Rome", 291022.0, 4645000.0, 0.0),
    ("chain", "Rome", 291044.0, 4645000.0, 0.0),
    ("other_zone", "Milan", 291000.0, 4645000.0, 0.0),
    ("pair", "Paris", 452000.0, 5416000.0, 0.0),
    ("pair", "Paris", 452020.0, 5416000.0, 0.0),
    ("scattered", "Madrid", 440000.0, 4479000.0, 100.0),
)
PLACE_SPACING_M = 300.0
IMAGE_JITTER_M = 8.0

# name, zone, letter, base easting, base northing, lat, lon,
# database grid (columns, rows), query sets {subset: (with positive, without)}
TEST_SETS = (
    ("sf_xs/test/database", "sf_xs/test/queries", 10, "S", 551000.0, 4180000.0,
     37.77, -122.42, (6, 4), {"test": (7, 3)}),
    ("tokyo_xs/test/database", "tokyo_xs/test/queries", 54, "S", 386000.0,
     3950000.0, 35.68, 139.69, (5, 4), {"test": (6, 2)}),
)
SVOX_GALLERY = "svox/images/test/gallery"
SVOX_QUERIES = {
    "snow": (4, 2),
    "rain": (4, 1),
    "sun": (5, 1),
    "night": (4, 3),
    "overcast": (5, 0),
}
SVOX_GEO = (30, "U", 620000.0, 5735000.0, 51.75, -1.26, (6, 5))
GRID_SPACING_M = 60.0
QUERY_OFFSET_M = (3.0, 15.0)
FAR_OFFSET_M = 1000.0


def filename(easting, northing, zone, letter, lat, lon, pano, heading, timestamp, note=""):
    return (
        f"@{easting:.2f}@{northing:.2f}@{zone}@{letter}@{lat:.6f}@{lon:.6f}"
        f"@{pano}@0@{heading}@0@0@2.5@{timestamp}@{note}@.jpg"
    )


def _write_image(path, rng):
    pixels = rng.integers(0, 256, size=(IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path, quality=85)


def _pano(rng):
    return "".join(rng.choice(list("0123456789abcdef"), size=12))


def _jitter(rng, scale):
    return rng.uniform(-scale, scale, size=2)


def _make_gsv(root, rng):
    folder = root / "gsv_xs/train"
    folder.mkdir(parents=True)
    plan = []
    for city in GSV_CITIES:
        for _ in range(ELIGIBLE_PLACES_PER_CITY):
            plan.append((city, int(rng.integers(4, 7)), None))
    cities_by_name = {city[0]: city for city in GSV_CITIES}
    for city_name, count in SMALL_PLACES:
        plan.append((cities_by_name[city_name], count, None))
    for special in SPECIAL_PLACES:
        plan.append((cities_by_name[special[1]], 4, special))

    per_city_index = {city[0]: 0 for city in GSV_CITIES}
    places = {}
    centroids = {}
    special_places = {}
    for place_number, (city, count, special) in enumerate(plan, start=1):
        name, zone, letter, east0, north0, lat0, lon0 = city
        index = per_city_index[name]
        per_city_index[name] += 1
        center = np.array(
            [east0 + (index % 5) * PLACE_SPACING_M, north0 + (index // 5) * PLACE_SPACING_M]
        )
        place_id = f"{place_number:04d}_{name}"
        spread = 0.0
        if special is not None:
            label, _, east, north, spread = special
            center = np.array([east, north])
            special_places.setdefault(label, []).append(place_id)
        places[place_id] = count
        place_xy = []
        for image_index in range(count):
            offset = np.array([image_index * spread, 0.0])
            east, north = np.round(center + offset + _jitter(rng, IMAGE_JITTER_M), 2)
            place_xy.append((east, north))
            image_name = filename(
                east, north, zone, letter,
                lat0 + rng.uniform(-0.01, 0.01), lon0 + rng.uniform(-0.01, 0.01),
                _pano(rng), int(rng.integers(0, 360)),
                f"20{int(rng.integers(10, 22))}{int(rng.integers(1, 13)):02d}",
                note=place_id,
            )
            _write_image(folder / image_name, rng)
        centroids[place_id] = np.mean(place_xy, axis=0)

    centroid_xy = np.array(list(centroids.values()))
    centroid_distances = np.linalg.norm(centroid_xy[:, None] - centroid_xy[None], axis=2)
    np.fill_diagonal(centroid_distances, np.inf)
    counts = np.array(list(places.values()))
    eligible = {pid: n for pid, n in places.items() if n >= MIN_IMAGES_PER_PLACE}
    histogram = {str(n): int((counts == n).sum()) for n in sorted(set(counts.tolist()))}
    return {
        "places": len(places),
        "images": int(counts.sum()),
        "images_per_place_histogram": histogram,
        "cities": {
            city[0]: {
                "places": sum(1 for pid in places if pid.endswith("_" + city[0])),
                "images": sum(n for pid, n in places.items() if pid.endswith("_" + city[0])),
            }
            for city in GSV_CITIES
        },
        "min_images_per_place": MIN_IMAGES_PER_PLACE,
        "eligible_places": len(eligible),
        "eligible_images": sum(eligible.values()),
        "discarded_places": len(places) - len(eligible),
        "discarded_images": int(counts.sum()) - sum(eligible.values()),
        "places_with_another_place_within_threshold": int(
            (centroid_distances.min(axis=1) <= POSITIVE_DIST_THRESHOLD).sum()
        ),
        "special_places": special_places,
    }


def _grid(east0, north0, columns, rows):
    return np.array(
        [
            [east0 + c * GRID_SPACING_M, north0 + r * GRID_SPACING_M]
            for r in range(rows)
            for c in range(columns)
        ]
    )


def _make_test_set(root, database_dir, query_sets, geo, rng):
    zone, letter, east0, north0, lat0, lon0, (columns, rows) = geo
    database_xy = np.round(_grid(east0, north0, columns, rows), 2)
    (root / database_dir).mkdir(parents=True)
    for east, north in database_xy:
        _write_image(
            root / database_dir
            / filename(east, north, zone, letter, lat0, lon0, _pano(rng),
                       int(rng.integers(0, 360)), "201906"),
            rng,
        )

    subsets = {}
    for subset, query_dir, (with_positive, without_positive) in query_sets:
        (root / query_dir).mkdir(parents=True)
        query_xy = []
        anchors = rng.choice(len(database_xy), size=with_positive, replace=False)
        for anchor in anchors:
            angle = rng.uniform(0, 2 * np.pi)
            radius = rng.uniform(*QUERY_OFFSET_M)
            query_xy.append(database_xy[anchor] + radius * np.array([np.cos(angle), np.sin(angle)]))
        for i in range(without_positive):
            query_xy.append(np.array([east0 - FAR_OFFSET_M - 100.0 * i, north0 - FAR_OFFSET_M]))
        query_xy = np.round(np.array(query_xy).reshape(-1, 2), 2)
        for east, north in query_xy:
            _write_image(
                root / query_dir
                / filename(east, north, zone, letter, lat0, lon0, _pano(rng),
                           int(rng.integers(0, 360)), "202001"),
                rng,
            )
        distances = np.linalg.norm(query_xy[:, None, :] - database_xy[None, :, :], axis=2)
        subsets[subset] = {
            "queries": len(query_xy),
            "queries_without_positives": int(
                (~(distances <= POSITIVE_DIST_THRESHOLD).any(axis=1)).sum()
            ),
        }
    return {"database_images": len(database_xy), "queries": subsets}


def generate(out_dir=DEFAULT_OUT, seed=0):
    """Create the dataset under ``out_dir`` and return the manifest."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        if not (out_dir / MANIFEST_NAME).is_file() and any(out_dir.iterdir()):
            raise FileExistsError(
                f"{out_dir} is not empty and was not created by this script; refusing to overwrite"
            )
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    rng = np.random.default_rng(seed)

    manifest = {
        "seed": seed,
        "positive_dist_threshold_m": POSITIVE_DIST_THRESHOLD,
        "gsv_xs": _make_gsv(out_dir, rng),
        "test_sets": {},
    }
    test_names = {"sf_xs": "SF-XS", "tokyo_xs": "Tokyo-XS"}
    for database_dir, query_dir, zone, letter, east0, north0, lat0, lon0, grid, queries in TEST_SETS:
        manifest["test_sets"][test_names[database_dir.split("/")[0]]] = _make_test_set(
            out_dir, database_dir,
            [(subset, query_dir, counts) for subset, counts in queries.items()],
            (zone, letter, east0, north0, lat0, lon0, grid), rng,
        )
    svox_root = Path(SVOX_GALLERY).parent
    manifest["test_sets"]["SVOX"] = _make_test_set(
        out_dir, SVOX_GALLERY,
        [(name, str(svox_root / f"queries_{name}"), counts) for name, counts in SVOX_QUERIES.items()],
        SVOX_GEO, rng,
    )
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    manifest = generate(args.out, args.seed)
    gsv = manifest["gsv_xs"]
    print(
        f"GSV-XS: {gsv['places']} places, {gsv['images']} images "
        f"({gsv['eligible_places']} places with >= {MIN_IMAGES_PER_PLACE} images)"
    )
    for name, test_set in manifest["test_sets"].items():
        queries = ", ".join(
            f"{subset}: {q['queries']} queries ({q['queries_without_positives']} without positives)"
            for subset, q in test_set["queries"].items()
        )
        print(f"{name}: {test_set['database_images']} database images; {queries}")
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
