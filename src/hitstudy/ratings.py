"""Produce one pair of fixed rankings per eligible MovieLens user."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .law import Pool

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
CUTOFF = datetime(1998, 1, 1, tzinfo=timezone.utc)
SEED = 20261228


@dataclass(frozen=True)
class Query:
    selected: Pool
    alternatives: tuple[Pool, ...]  # includes the selected target


def read_ratings(archive: Path):
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("unexpected archive digest, use the original MovieLens 100K zip")
    with ZipFile(BytesIO(raw)) as source, source.open("ml-100k/u.data") as stream:
        ratings = np.loadtxt(stream, dtype=np.int64)
    if ratings.shape != (100000, 4) or len(np.unique(ratings[:, :2], axis=0)) != len(ratings):
        raise ValueError("unexpected shape or repeated user/item pair")
    return ratings


def comparison(a, b, priority, eligible, target):
    """Use smaller priority as a tiebreaker, consistent for every subset."""
    if not eligible[target]:
        raise ValueError("target must be eligible")

    def ahead(score):
        tied_ahead = (score == score[target]) & (priority < priority[target])
        return eligible & ((score > score[target]) | tied_ahead)

    beats_a, beats_b = ahead(a), ahead(b)
    return Pool(int((beats_a & beats_b).sum()), int((beats_a & ~beats_b).sum()),
                int((beats_b & ~beats_a).sum()), int((eligible & ~beats_a & ~beats_b).sum()) - 1)


def fit_scores(positive):
    """Columns are training movies. Integer units keep Jaccard ties reproducible."""
    # The binary dot products are exact for this small table in float64.
    matrix = positive.astype(np.float64)
    common = (matrix.T @ matrix).astype(np.int64)
    popularity = np.diag(common).copy()
    union = popularity[:, None] + popularity[None, :] - common
    similarity = 1_000_000 * common // np.maximum(1, union)
    return similarity, popularity


def build_pools(ratings, cutoff=int(CUTOFF.timestamp()), min_likes=5, seed=SEED):
    """Restrict both models and the candidate catalog to pre-cutoff information."""
    before = ratings[ratings[:, 3] < cutoff]
    after = ratings[ratings[:, 3] >= cutoff]
    if not len(before) or not len(after):
        raise ValueError("time split needs observations on both sides")
    users, user_index = np.unique(before[:, 0], return_inverse=True)
    catalog, item_index = np.unique(before[:, 1], return_inverse=True)
    seen = np.zeros((len(users), len(catalog)), dtype=bool)
    positive = np.zeros_like(seen)
    seen[user_index, item_index] = True
    positive[user_index, item_index] = before[:, 2] >= 4
    similarity, popularity = fit_scores(positive)
    priority = np.random.default_rng([seed, 0]).permutation(len(catalog))

    future = defaultdict(set)
    movie_index = {int(movie): i for i, movie in enumerate(catalog)}
    for user, item, score, _ in after:
        if score >= 4 and item in movie_index:
            future[int(user)].add(movie_index[item])

    pools = []
    enough = 0
    for row, user in enumerate(users):
        if positive[row].sum() < min_likes:
            continue
        enough += 1
        options = sorted(j for j in future[int(user)] if not seen[row, j])
        if not options:
            continue
        # Each user's target draw is independent of loop order and the tie order.
        rng = np.random.default_rng([seed, 1, int(user)])
        selected = int(rng.integers(len(options)))
        jaccard = similarity[positive[row]].sum(axis=0)
        candidates = ~seen[row]
        alternatives = tuple(comparison(jaccard, popularity, priority, candidates, j)
                             for j in options)
        pools.append(Query(alternatives[selected], alternatives))
    if not pools:
        raise ValueError("no eligible evaluation queries")
    summary = {
        "cutoff_utc": datetime.fromtimestamp(cutoff, tz=timezone.utc).isoformat(),
        "train_rows": len(before), "test_rows": len(after), "train_items": len(catalog),
        "train_users": len(users), "with_enough_likes": enough, "min_likes": min_likes,
        "queries": len(pools), "seed": seed,
        "possible_targets": sum(len(q.alternatives) for q in pools),
        "competitor_range": [min(q.selected.size for q in pools), max(q.selected.size for q in pools)],
    }
    return pools, summary
