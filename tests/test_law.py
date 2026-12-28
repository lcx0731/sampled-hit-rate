"""Direct enumeration uses item identities instead of combinations of counts."""

from fractions import Fraction as F
from itertools import combinations, product

import numpy as np
import pytest

from hitstudy.law import Pool, gap_distribution, hit_law, marginal


def outcomes(pool, m, k):
    flags = ([(1, 1)] * pool.both + [(1, 0)] * pool.only_a
             + [(0, 1)] * pool.only_b + [(0, 0)] * pool.neither)
    for indices in combinations(range(len(flags)), m):
        yield tuple(int(sum(flags[i][j] for i in indices) < k) for j in (0, 1))


def test_all_pools_up_to_six_competitors():
    for counts in product(range(7), repeat=4):
        if sum(counts) > 6:
            continue
        pool = Pool(*counts)
        for m in range(pool.size + 1):
            for k in range(1, m + 2):
                law = hit_law(pool, m, k)
                ref = list(outcomes(pool, m, k))
                assert law.a == F(sum(a for a, b in ref), len(ref))
                assert law.b == F(sum(b for a, b in ref), len(ref))
                assert law.joint == F(ref.count((1, 1)), len(ref))


@pytest.mark.parametrize("shared", [True, False])
def test_gap_convolution_matches_explicit_product(shared):
    pools = [Pool(1, 1, 0, 2), Pool(0, 2, 1, 1), Pool(0, 0, 1, 2)]
    choices = []
    for p in pools:
        pairs = list(outcomes(p, 2, 1))
        if shared:
            choices.append([a-b for a, b in pairs])
        else:
            choices.append([one[0]-two[1] for one, two in product(pairs, repeat=2)])
    counts = np.bincount([sum(v) + len(pools) for v in product(*choices)],
                         minlength=2*len(pools)+1)
    actual = gap_distribution([hit_law(p, 2, 1) for p in pools], shared=shared)
    np.testing.assert_allclose(actual, counts / counts.sum(), atol=1e-15)


def test_identical_orders_cancel_only_if_sampling_is_shared():
    law = hit_law(Pool(1, 0, 0, 1), 1, 1)
    assert law.difference(shared=True) == (0, 1, 0)
    assert law.difference(shared=False) == (F(1, 4), F(1, 2), F(1, 4))


def test_same_ranks_can_have_different_joint_laws():
    disjoint, identical = Pool(0, 2, 2, 0), Pool(2, 0, 0, 2)
    assert disjoint.ranks == identical.ranks == (3, 3)
    assert hit_law(disjoint, 1, 1).joint == 0
    assert hit_law(identical, 1, 1).joint == F(1, 2)


def test_rank_reversal_in_expectation():
    pools = (Pool(0, 0, 1, 4), Pool(1, 4, 0, 0))
    assert [p.ranks for p in pools] == [(1, 2), (6, 2)]
    for m, expected in [(5, (F(1, 2), 0)), (2, (F(1, 2), F(3, 5)))]:
        laws = [hit_law(p, m, 1) for p in pools]
        assert (sum(h.a for h in laws)/2, sum(h.b for h in laws)/2) == expected


def test_bad_sizes_cutoffs_and_empty_study_are_rejected():
    with pytest.raises(ValueError):
        Pool(-1, 0, 0, 0)
    for m, k in [(-1, 1), (3, 1), (1, 0), (True, 1)]:
        with pytest.raises(ValueError):
            hit_law(Pool(0, 1, 1, 0), m, k)
    with pytest.raises(ValueError):
        marginal(4, 6, 1, 1)
    with pytest.raises(ValueError):
        gap_distribution([], shared=True)
