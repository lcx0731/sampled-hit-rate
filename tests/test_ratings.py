"""Synthetic ratings only. No external data needed for these tests."""

import numpy as np
import pytest

from hitstudy.experiment import all_targets, compare
from hitstudy.law import Pool
from hitstudy.ratings import Query, build_pools, comparison, fit_scores, read_ratings


def rows():
    # User 1 has two future likes in the training catalog. User 2 has none.
    return np.array([
        [1, 1, 5, 1], [1, 2, 1, 1], [2, 1, 4, 1], [2, 3, 4, 2],
        [2, 4, 5, 3], [2, 5, 1, 3], [1, 3, 4, 4], [1, 4, 5, 5],
        [1, 6, 5, 6], [3, 1, 5, 5], [2, 2, 1, 5],
    ])


def test_time_boundary_catalog_and_seen_exclusion():
    queries, info = build_pools(rows(), cutoff=4, min_likes=1)
    assert info["train_rows"] == 6
    assert info["train_items"] == 5
    assert info["queries"] == 1
    assert info["possible_targets"] == 2
    # The low-rated training movie is excluded too. Three candidates include the target.
    assert all(p.size == 2 for p in queries[0].alternatives)
    assert queries[0].selected in queries[0].alternatives


def test_input_order_and_future_only_items_do_not_change_rankings():
    base = rows()
    original, _ = build_pools(base, cutoff=4, min_likes=1)
    changed = np.vstack([base[::-1], [1, 99, 5, 20], [4, 5, 5, 21]])
    assert build_pools(changed, cutoff=4, min_likes=1)[0] == original


def test_model_scores_with_unliked_movie():
    affinity, counts = fit_scores(np.array([[1, 1, 0], [0, 1, 0], [1, 0, 0]], dtype=bool))
    np.testing.assert_array_equal(counts, [2, 2, 0])
    np.testing.assert_array_equal(affinity, [
        [1000000, 333333, 0], [333333, 1000000, 0], [0, 0, 0],
    ])


def test_priority_and_mask_give_a_consistent_total_order():
    a = np.array([9, 1, 1, 1, 4])
    b = np.array([9, 4, 4, 5, 2])
    priority = np.array([0, 2, 1, 3, 4])
    mask = np.array([False, True, True, True, True])
    assert comparison(a, b, priority, mask, 1) == Pool(1, 1, 1, 0)
    with pytest.raises(ValueError):
        comparison(a, b, priority, mask, 0)


def test_target_sensitivity_preserves_equal_user_weights():
    win, lose = Pool(0, 0, 1, 2), Pool(0, 1, 0, 2)
    queries = [Query(win, (win,)), Query(lose, (lose, lose, win, win))]
    assert all_targets(queries, None, 1) == {"jaccard": .75, "popularity": .25}
    result = compare(queries, None, 1)
    assert result["shared"]["ties"] == 1
    assert result["gap_pp"] == result["independent"]["gap_sd_pp"] == 0


def test_invalid_split_and_bad_download(tmp_path):
    with pytest.raises(ValueError):
        build_pools(rows(), cutoff=1)
    with pytest.raises(ValueError):
        build_pools(rows(), cutoff=4, min_likes=99)
    path = tmp_path / "bad.zip"
    path.write_bytes(b"bad archive")
    with pytest.raises(ValueError, match="digest"):
        read_ratings(path)
