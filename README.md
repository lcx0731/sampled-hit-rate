# Can a smaller candidate set change the winning recommender?

On a time split of MovieLens 100K, **popularity** placed 12 of 132 held-out
movies in the top ten. **Item Jaccard** placed 10. Keep those targets and
scores fixed, draw 499 competing movies per user, and the Jaccard model
wins **96.41%** of paired evaluations.

There is a second sensitivity. At 499 competitors, averaging over every
eligible choice of target within each user changes the expected Jaccard
lead of 2.87 percentage points to a **0.25-point deficit**. The apparent
winner depends on both choices in the evaluation.

![Expected Hit@10 differences for fixed and averaged targets, alongside model win and tie probabilities for shared samples](results/comparison.png)

## Results

Each evaluation ranks one target movie alongside the indicated number of
competitors. A hit means the target ranks tenth or better. Both models
receive the same competitor sample for each user. Samples are independent
between users. Rates in the first two columns average over the possible
samples with one fixed target per user.

| Competitors | Jaccard Hit@10 | Popularity Hit@10 | Jaccard wins | Tie | Popularity wins |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 19 | 82.31% | 81.02% | 71.82% | 14.06% | 14.12% |
| 49 | 53.75% | 55.65% | 15.75% | 9.38% | 74.87% |
| 99 | 36.34% | 38.74% | 9.34% | 7.40% | 83.25% |
| 199 | 26.41% | 23.57% | 92.58% | 4.48% | 2.94% |
| 499 | 16.22% | 13.35% | 96.41% | 2.61% | 0.98% |
| 899 | 9.20% | 10.72% | 1.59% | 7.14% | 91.27% |
| All | 7.58% | 9.09% | 0% | 0% | 100% |

**What does a win probability measure?** It is the chance of having more
hits across this fixed set of users when the competitor sets are redrawn.
It does not measure uncertainty over future users. Separately sampling
competitors for each model leaves the marginal means unchanged but can
move the variance. With 99 competitors, the standard deviation of the
gap was 2.11 points with shared samples and 2.34 with independent draws.

[Aggregate results](results/summary.json) include both sampling schemes
and the sensitivity to target selection. The fixed-target probabilities
come from counting subsets and convolving their distributions. No Monte
Carlo draws enter the table.

## Reproduce

Use Python 3.11–3.13 from the repository root. The unit tests use small
constructed examples and run offline after installation.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
```

For the research example, review the [GroupLens data terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt)
and download the original archive. The reader verifies its SHA-256 digest
and opens only the ratings file in memory.

```sh
curl --fail --location --retry 3 --output .ratings.zip \
  'https://files.grouplens.org/datasets/movielens/ml-100k.zip'
hit-study --archive .ratings.zip --output reproduced
cmp results/summary.json reproduced/summary.json
```

The last command is silent on a match. The CLI also writes
`reproduced/comparison.png`. Only aggregate outputs are published.
If your command-line client cannot verify the GroupLens certificate
chain, download the ZIP from the [official page](https://grouplens.org/datasets/movielens/100k/)
with a browser that validates it and pass its path to `--archive`.

## Evaluation design

1. **Freeze at 1998-01-01 00:00 UTC.** Use the 52,899 earlier ratings to
   define the 1,493-movie catalog, profiles and scores. Exclude every
   movie the user already rated, including low ratings.
2. **Select returning users.** Require at least five earlier ratings of
   four or five stars and at least one later four- or five-star rating
   on an eligible movie. The resulting 132 users have 969–1,485
   competitors each. Other future likes remain in the candidate set.
3. **Score the catalog.** Popularity counts training users who liked the
   item. Jaccard sums similarities to the user's liked movies. Each
   similarity is the intersection size of the two movies' training fan
   sets divided by their union size, floored to millionths. Empty unions
   get zero. A single seeded permutation of the training items resolves
   ties consistently across both models and all subsets.
4. **Choose targets.** The main experiment selects one eligible positive
   uniformly per user with seed 20261228 and separate per-user random
   streams. The sensitivity analysis averages hit probabilities across
   all 3,116 eligible user–movie pairs within each user first, keeping
   equal user weights. The tie order stays fixed.

### Counting shared samples

For one target, group the other movies by which model ranks them above
the target. Let the four group sizes be `B` (both), `A` (Jaccard only),
`P` (popularity only), and `R` (neither). A uniform sample of size `m`
without replacement with group counts `i,j,t,u` has probability

```text
C(B,i) C(A,j) C(P,t) C(R,u) / C(B+A+P+R,m)     where u = m-i-j-t
```

Both models hit when `i+j < k` and `i+t < k`. [The implementation](src/hitstudy/law.py)
sums over those small counts, with at most O(k³) terms per query. It keeps
individual probabilities as exact fractions. Subtracting the joint hit
probability from each marginal gives the two ways a query can favor one
model. The remaining mass is a tie. A float64 convolution across users
gives the distribution of the total hit difference.

The [tests](tests/test_law.py) enumerate all pools with up to six
competitors, check the paired distribution against direct enumeration,
and show how identical marginal ranks can have different joint laws.

## Interpretation and limits

When feasible, measure Hit@10 on the full eligible catalog. If a sampled
benchmark is necessary, report the target rule, competitor count, sampling
scheme and how ties are handled. Repeating the same sampling design can
estimate its own mean very precisely while preserving a ranking reversal.

This study uses one historical split and two simple models. Rating
timestamps need not be viewing times. Unrated items have unknown relevance,
and the study does not estimate engagement or causal effects. The target
choice analysis varies the held-out movie while keeping users, training
data and tie order fixed.

## Sources and license

- [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) was collected
  by the GroupLens Research Project at the University of Minnesota.
  F. Maxwell Harper and Joseph A. Konstan (2015),
  [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).
  The dataset remains subject to the GroupLens terms and is excluded from
  this repository. No endorsement is implied.
- For background on sampling bias, see Walid Krichene and Steffen Rendle
  (2020), [On Sampled Metrics for Item Recommendation](https://research.google/pubs/on-sampled-metrics-for-item-recommendation/).
- The code is available under the [MIT License](LICENSE).
