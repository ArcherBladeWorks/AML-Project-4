"""Hand-computed example for recall_at_n."""

import numpy as np
import pytest

from evaluation import find_positives, recall_at_n

E0, N0 = 550000.0, 4180000.0


def _name(easting, northing, zone="10@S"):
    return f"@{easting}@{northing}@{zone}@37.77@-122.41@pano@0@90@0@0@2.5@201909@@.jpg"


DATABASE = [
    _name(E0, N0),  # 0 m from q0
    _name(E0 + 20, N0),  # 20 m from q0
    _name(E0, N0 + 25),  # exactly 25 m from q0
    _name(E0 + 300, N0),  # 10 m from q1
    _name(E0 + 300, N0 + 35.5),  # 25.5 m from q1
]
QUERIES = [_name(E0, N0), _name(E0 + 300, N0 + 10), _name(E0 + 2000, N0)]
# One-hot database descriptors: a query descriptor holds its similarities.
DATABASE_DESCRIPTORS = np.eye(5, dtype=np.float32)
SIMILARITIES = np.array(
    [
        [0.30, 0.50, 0.10, 0.90, 0.70],  # first positive at rank 3
        [0.10, 0.20, 0.30, 0.95, 0.40],  # positive at rank 1
        [0.90, 0.80, 0.70, 0.60, 0.50],  # no positive exists
    ],
    dtype=np.float32,
)


def test_positives_use_an_inclusive_threshold():
    positives = find_positives(DATABASE, QUERIES, 25.0)
    assert [sorted(p.tolist()) for p in positives] == [[0, 1, 2], [3], []]


def test_recall_excludes_queries_without_positives():
    metrics = recall_at_n(DATABASE_DESCRIPTORS, SIMILARITIES, DATABASE, QUERIES, 25.0)
    assert [metrics[f"R@{n}"] for n in (1, 5, 10, 20)] == [50.0, 100.0, 100.0, 100.0]
    assert metrics["all_queries"] == {"R@1": 33.33, "R@5": 66.67, "R@10": 66.67, "R@20": 66.67}
    assert metrics["hits"] == {"R@1": 1, "R@5": 2, "R@10": 2, "R@20": 2}
    assert metrics["queries"] == 3
    assert metrics["queries_evaluated"] == 2
    assert metrics["queries_without_positives"] == 1


def test_query_order_does_not_matter():
    order = [2, 0, 1]
    assert recall_at_n(
        DATABASE_DESCRIPTORS, SIMILARITIES[order], DATABASE, [QUERIES[i] for i in order], 25.0
    ) == recall_at_n(DATABASE_DESCRIPTORS, SIMILARITIES, DATABASE, QUERIES, 25.0)


def test_no_query_with_positives_is_an_error():
    with pytest.raises(ValueError, match="None of the 1 queries has a database image within 25.0 m"):
        recall_at_n(DATABASE_DESCRIPTORS, SIMILARITIES[2:], DATABASE, QUERIES[2:], 25.0)


def test_utm_zone_is_used_only_when_requested():
    database = [_name(E0, N0, zone="11@S"), _name(E0 + 10, N0)]
    query = [_name(E0, N0)]
    assert sorted(find_positives(database, query, 25.0)[0].tolist()) == [0, 1]
    assert find_positives(database, query, 25.0, same_utm_zone=True)[0].tolist() == [1]
    only_other_zone = find_positives(database[:1], query, 25.0, same_utm_zone=True)
    assert only_other_zone[0].tolist() == []
