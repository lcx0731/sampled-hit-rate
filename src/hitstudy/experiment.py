"""Compare the same users and fitted models across evaluation protocols."""

from math import fsum
from statistics import fmean

import numpy as np

from .law import gap_distribution, hit_law, marginal
from .ratings import build_pools

K = 10
BUDGETS = (19, 49, 99, 199, 499, 899, None)


def sampling_stats(mass):
    n = len(mass) // 2
    gaps = np.arange(-n, n + 1) / n
    mean = gaps @ mass
    sd = np.sqrt(((gaps - mean)**2) @ mass)
    return {
        "jaccard_wins": round(float(mass[n+1:].sum()), 8),
        "ties": round(float(mass[n]), 8),
        "popularity_wins": round(float(mass[:n].sum()), 8),
        "gap_sd_pp": round(float(100 * sd), 6),
    }


def all_targets(queries, m, k):
    # Replacing the seed by the uniform expectation must preserve equal user weights.
    result = {}
    for model, name in enumerate(("jaccard", "popularity")):
        users = []
        for query in queries:
            weights = [marginal(p.size, p.ranks[model], p.size if m is None else m, k)
                       for p in query.alternatives]
            users.append(fsum(map(float, weights)) / len(weights))
        result[name] = round(fmean(users), 8)
    return result


def compare(queries, m, k):
    selected = [q.selected for q in queries]
    laws = [hit_law(p, p.size if m is None else m, k) for p in selected]
    a, b = fmean(float(v.a) for v in laws), fmean(float(v.b) for v in laws)
    row = {
        "competitors": "all" if m is None else m,
        "jaccard": round(a, 8), "popularity": round(b, 8),
        "gap_pp": round(100*(a-b), 6),
        "uniform_target_mean": all_targets(queries, m, k),
    }
    for shared, label in ((True, "shared"), (False, "independent")):
        mass = gap_distribution(laws, shared=shared)
        n = len(laws)
        if abs(mass @ np.arange(-n, n+1) / n - (a-b)) > 1e-12:
            raise ArithmeticError("paired distribution disagrees with marginal means")
        row[label] = sampling_stats(mass)
    return row


def study(ratings):
    queries, meta = build_pools(ratings)
    return {
        "split": meta, "k": K,
        "protocols": [compare(queries, m, K) for m in BUDGETS],
    }
