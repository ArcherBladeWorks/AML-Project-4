"""Descriptor extraction and recall evaluation."""

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

from datasets.split import utm_zones_from_paths, validation_sets
from datasets.test_dataset import PathDataset, benchmark_sets, coordinates_from_paths
from datasets.transforms import list_images, make_transform

RECALL_VALUES = (1, 5, 10, 20)


def extract_descriptors(model, paths, device, batch_size, num_workers):
    loader = DataLoader(
        PathDataset(paths, make_transform()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    descriptors = np.empty((len(paths), model.output_dim), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for images, indices in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                batch_descriptors = model(images)
            descriptors[indices.numpy()] = batch_descriptors.cpu().numpy()
    return descriptors


def find_positives(database_paths, query_paths, threshold, same_utm_zone=False):
    """Return, for each query, the indices of the database images within ``threshold`` m.

    Coordinates of different UTM zones are not comparable. The zone is checked
    only with ``same_utm_zone``, for GSV-XS: each test set lies in one zone, and
    SVOX filenames do not hold the zone.
    """
    database_xy = coordinates_from_paths(database_paths)
    query_xy = coordinates_from_paths(query_paths)
    if same_utm_zone:
        database_zones = utm_zones_from_paths(database_paths)
        query_zones = utm_zones_from_paths(query_paths)
    else:
        database_zones = np.zeros(len(database_paths))
        query_zones = np.zeros(len(query_paths))

    positives = [np.empty(0, dtype=np.int64)] * len(query_paths)
    for zone in np.unique(query_zones):
        database_indices = np.flatnonzero(database_zones == zone)
        query_indices = np.flatnonzero(query_zones == zone)
        if len(database_indices) == 0:
            continue
        neighbors = NearestNeighbors(n_jobs=-1).fit(database_xy[database_indices])
        found = neighbors.radius_neighbors(
            query_xy[query_indices], radius=threshold, return_distance=False
        )
        for query_index, local_indices in zip(query_indices, found):
            positives[query_index] = database_indices[local_indices]
    return positives


def recall_at_n(
    database_descriptors,
    query_descriptors,
    database_paths,
    query_paths,
    threshold,
    same_utm_zone=False,
):
    """Compute Recall@N over the queries with at least one positive.

    ``R@N`` is the percentage of evaluated queries with a positive among the
    first N retrieved images. Queries without any database image within the
    threshold cannot be localized and are excluded; ``all_queries`` reports the
    recall with those queries counted as errors.
    """
    if len(database_paths) == 0 or len(query_paths) == 0:
        raise ValueError("Recall evaluation requires non-empty database and query sets.")
    positives = find_positives(database_paths, query_paths, threshold, same_utm_zone)
    evaluated = np.flatnonzero([len(indices) > 0 for indices in positives])
    if len(evaluated) == 0:
        raise ValueError(
            f"None of the {len(query_paths)} queries has a database image within {threshold} m; "
            "check the coordinates in the filenames and the threshold."
        )

    k = min(max(RECALL_VALUES), len(database_paths))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    database = torch.from_numpy(database_descriptors).to(device)
    queries = torch.from_numpy(query_descriptors[evaluated])
    hits = dict.fromkeys(RECALL_VALUES, 0)
    with torch.inference_mode():
        for start in range(0, len(queries), 256):
            query_batch = queries[start : start + 256].to(device)
            predictions = (query_batch @ database.T).topk(k, dim=1).indices.cpu().numpy()
            for offset, ranked_indices in enumerate(predictions):
                correct = np.isin(ranked_indices, positives[evaluated[start + offset]])
                for value in RECALL_VALUES:
                    hits[value] += int(correct[:value].any())

    def percentages(total):
        return {f"R@{value}": round(100 * hits[value] / total, 2) for value in RECALL_VALUES}

    return {
        **percentages(len(evaluated)),
        "all_queries": percentages(len(query_paths)),
        "hits": {f"R@{value}": hits[value] for value in RECALL_VALUES},
        "queries": len(query_paths),
        "queries_evaluated": len(evaluated),
        "queries_without_positives": len(query_paths) - len(evaluated),
        "database_images": len(database_paths),
        "positive_distance_threshold_m": threshold,
    }


def evaluate_benchmarks(model, data_root, dataset_names, device, args):
    """Yield ``(dataset name, {subset: metrics})`` as soon as each test set is done."""
    benchmarks = [
        (
            dataset_name,
            list_images(database_folder),
            [(subset_name, list_images(folder)) for subset_name, folder in query_sets],
        )
        for dataset_name, database_folder, query_sets in benchmark_sets(data_root, dataset_names)
    ]
    for dataset_name, database_paths, query_sets in benchmarks:
        database_descriptors = extract_descriptors(
            model, database_paths, device, args.eval_batch_size, args.num_workers
        )
        results = {}
        for subset_name, query_paths in query_sets:
            query_descriptors = extract_descriptors(
                model, query_paths, device, args.eval_batch_size, args.num_workers
            )
            results[subset_name] = recall_at_n(
                database_descriptors,
                query_descriptors,
                database_paths,
                query_paths,
                args.positive_dist_threshold,
            )
            print(f"{dataset_name} / {subset_name}: {format_metrics(results[subset_name])}")
        yield dataset_name, results


def evaluate_validation(model, places, validation_ids, device, args):
    """Evaluate the GSV-XS validation split with the rules used on the test sets."""
    database_paths, query_paths = validation_sets(
        places, validation_ids, args.split_seed, args.val_max_places
    )
    descriptors = extract_descriptors(
        model, database_paths + query_paths, device, args.eval_batch_size, args.num_workers
    )
    return recall_at_n(
        descriptors[: len(database_paths)],
        descriptors[len(database_paths) :],
        database_paths,
        query_paths,
        args.positive_dist_threshold,
        same_utm_zone=True,
    )


def format_metrics(metrics):
    recalls = ", ".join(f"R@{value}={metrics[f'R@{value}']:.2f}" for value in RECALL_VALUES)
    return (
        f"{recalls} ({metrics['queries_evaluated']} of {metrics['queries']} queries evaluated, "
        f"{metrics['queries_without_positives']} excluded without positives, "
        f"{metrics['database_images']} database images)"
    )
