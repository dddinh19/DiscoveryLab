# DiscoveryLab · Movie recommendation and ranking

How much does personalization add once popular movies are ranked by recency? DiscoveryLab compares a personalized ranker with popularity baselines and a linear collaborative filter (EASE). It also includes a local demo for exploring cold starts, genre diversity and the effect of excluding previously rated movies.

## MovieLens results

The January–June 2023 holdout used a fixed sample of 2,500 users from MovieLens 32M. Of those, 88 had an eligible new positive rating in the test window. Higher NDCG@10 means that the model placed relevant movies closer to the top.

| Cohort | Users | Lifetime popularity | 365-day decay | Logistic ranker | EASE |
|---|---:|---:|---:|---:|---:|
| Returning | 59 | 0.0759 | 0.0802 | 0.1027 | 0.1230 |
| New | 29 | 0.4423 | 0.4536 | 0.4536 | 0.4536 |
| All | 88 | 0.1967 | 0.2033 | 0.2183 | 0.2319 |

For returning users, the ranker improved mean NDCG@10 by 0.0225 over decayed popularity. The 95% paired bootstrap interval ran from −0.0034 to +0.0498. The interval for EASE also included zero. These results leave the advantage of personalization uncertain. Both personalized methods used the same decay fallback for new users.

[Holdout results](DiscoveryLab/FRESH_HOLDOUT_RESULTS.md) · [Frozen protocol](DiscoveryLab/FRESH_HOLDOUT_PROTOCOL.md) · [Earlier rolling comparison](DiscoveryLab/ROLLING_RESULTS.md) · [Selection protocol](DiscoveryLab/ROLLING_PROTOCOL.md)

## Run a synthetic demo

Use Python 3.11. Skip the first two commands if you are already in the repository root. Training runs locally on CPU. The demo generates synthetic movies and ratings, tests model serialization and writes the evaluation to `DiscoveryLab/outputs/demo/REPORT.md`.

```sh
git clone https://github.com/dddinh19/DiscoveryLab.git
cd DiscoveryLab
python3.11 -m venv .venv-ml
.venv-ml/bin/python -m pip install -r requirements.txt
./run.sh demo --quick
./run.sh test
./run.sh recommend --user 1 --k 10 --discovery 0.3
./run.sh recommend --user -1 --liked 1 7 13
./run.sh serve
```

Open [the local app](http://127.0.0.1:8765/) and compare the same user across ranking methods. Use a negative user ID to simulate a new viewer. The Experiment results tab reports the loaded run. The demo uses eight epochs with `--quick` and 24 without it. Its scores describe synthetic preferences. Run the demo before the full test suite to enable model and HTTP tests.

## Reproduce the 2023 holdout

Download [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) under the GroupLens terms and place the official `ratings.csv` and `movies.csv` files in `DiscoveryLab/data/raw/ml-32m/`. Keep the original bytes for checksum verification. The runner reads the full ratings CSV and trains on sampled histories. Use a fresh output directory for each run.

```sh
.venv-ml/bin/python -m pip install -r DiscoveryLab/requirements-rolling.txt
.venv-ml/bin/python -m DiscoveryLab.fresh_holdout --output DiscoveryLab/outputs/holdout
```

Review `summary.json` and `per_user.csv.gz` in that directory. The earlier rolling experiment depended on an enriched catalog and two saved baseline runs that are excluded from the repository. The 2023 holdout uses official MovieLens data and needs neither archive.

## How the demo works

1. Split ratings in chronological order. Use only past events for retrieval and hold out later ratings for evaluation.
2. Compare pairwise and pointwise matrix factorization in PyTorch. Combine collaborative, genre and popularity candidates with reciprocal rank fusion.
3. Fit a logistic ranker on historical snapshots. Tune the diversity weight on validation while retaining at least 95% of the baseline NDCG.
4. Exclude rated and explicitly liked titles, then measure candidate recall, ranking quality, catalog coverage and genre diversity. Save and reload model parameters to verify the same recommendations.

See the [pipeline and CSV guide](DiscoveryLab/README.md) for custom MovieLens training, cutoff conventions and additional metrics. The 2023 study uses the separate [holdout runner](DiscoveryLab/fresh_holdout.py) and [rolling models](DiscoveryLab/rolling_models.py).
