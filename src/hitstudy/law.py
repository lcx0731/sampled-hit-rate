"""Count paired Hit@K outcomes without sampling the candidates."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb

import numpy as np


@dataclass(frozen=True)
class Pool:
    """Counts of competitors beating the target under two fixed total orders."""

    both: int
    only_a: int
    only_b: int
    neither: int

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in
               (self.both, self.only_a, self.only_b, self.neither)):
            raise ValueError("competitor counts must be nonnegative integers")

    @property
    def size(self):
        return self.both + self.only_a + self.only_b + self.neither

    @property
    def ranks(self):
        return 1 + self.both + self.only_a, 1 + self.both + self.only_b


@dataclass(frozen=True)
class Hits:
    a: Fraction
    b: Fraction
    joint: Fraction

    def difference(self, *, shared: bool):
        """Exact masses for -1, 0, +1 in the hit indicator A minus B."""
        together = self.joint if shared else self.a * self.b
        return self.b - together, 1 - self.a - self.b + 2*together, self.a - together


@lru_cache(maxsize=16384)
def _choose(n, r):
    return comb(n, r) if 0 <= r <= n else 0


def marginal(size, rank, m, k):
    """Single-model Hit@K probability for a one-based rank among size+1 items."""
    if (any(type(v) is not int for v in (size, rank, m, k))
            or not 1 <= rank <= size + 1 or not 0 <= m <= size or k < 1):
        raise ValueError("invalid catalog size, rank, sample size or cutoff")
    if rank <= k or m < k:
        return Fraction(1)
    if m == size:
        return Fraction(0)
    beating = rank - 1
    hits = sum(_choose(beating, x) * _choose(size - beating, m-x) for x in range(k))
    return Fraction(hits, _choose(size, m))


def hit_law(pool: Pool, m: int, k: int) -> Hits:
    """Use the same uniform subset of m distinct competitors for A and B."""
    if type(m) is not int or not 0 <= m <= pool.size:
        raise ValueError("m must be between zero and the number of competitors")
    if type(k) is not int or k <= 0:
        raise ValueError("k must be a positive integer")
    a, b = (marginal(pool.size, rank, m, k) for rank in pool.ranks)
    if a in (0, 1) or b in (0, 1):
        return Hits(a, b, a*b)

    # Given i common winners, each exclusive group can contribute at most k-1-i.
    joint = 0
    for i in range(min(pool.both + 1, k)):
        for j in range(min(pool.only_a + 1, k - i)):
            lo = max(0, m - i - j - pool.neither)
            hi = min(pool.only_b, k - 1 - i, m - i - j)
            ways = sum(_choose(pool.only_b, t) * _choose(pool.neither, m-i-j-t)
                       for t in range(lo, hi + 1))
            joint += _choose(pool.both, i) * _choose(pool.only_a, j) * ways
    return Hits(a, b, Fraction(joint, _choose(pool.size, m)))


def gap_distribution(laws, *, shared: bool):
    """Probability vector for the sum of independent query gaps, from -n to +n."""
    mass = np.ones(1, dtype=np.float64)
    for law in laws:
        step = law.difference(shared=shared)
        if min(step) < 0 or sum(step) != 1:
            raise ValueError("invalid pair probabilities")
        mass = np.convolve(mass, np.asarray(step, dtype=np.float64))
    if mass.size == 1:
        raise ValueError("at least one query is required")
    if abs(mass.sum() - 1) > 1e-11:
        raise ArithmeticError("lost probability in convolution")
    return mass / mass.sum()
