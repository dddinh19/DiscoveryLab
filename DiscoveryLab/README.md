# DiscoveryLab · Pipeline and CSV guide

[Installation and experiment summaries](../README.md)

## Run

```sh
./run.sh discovery demo
./run.sh discovery recommend --user 1 --k 10 --discovery 0.3
./run.sh discovery recommend --user -1 --liked 1 7 13
```

Commands are run from the repository root. Default outputs are in `DiscoveryLab/outputs/demo/`.

## Pipeline

1. Load ratings and catalog, validate identifiers and rating ranges, and retain explicit temporal windows.
2. Use an inner training-period split to fit MF features and train a logistic relevance ranker on subsequent positives versus unobserved proxy negatives.
3. Compare BPR and pointwise BCE matrix factorization on the validation window.
4. Compare discovery gains 0, 0.15, 0.3, and 0.5 on validation, retaining at least 95% of the no-diversity NDCG and maximizing diversity among qualifying settings.
5. Refit the selected MF objective using history through the end of validation and keep test labels out of training and selection.
6. Evaluate popularity, genre profile, MF, and retrieval-plus-ranking on the same test population.
7. Save the model and verify identical recommendations after reload.

Candidates combine MF, genre, and popularity results with reciprocal rank fusion under one bounded candidate budget. The learned ranker orders those candidates. Discovery reranking trades relevance against novelty and genre redundancy.

For unknown users, liked movies form a genre profile. Without likes, the fallback uses popularity. Every historically rated movie is excluded, including disliked ones.

## Real MovieLens data

Obtain [MovieLens from GroupLens](https://grouplens.org/datasets/movielens/25m/) and follow its data terms. Use `ratings.csv` and `movies.csv`.

Choose timestamps for your data. For example, a bounded training run could use the following cutoffs.

```sh
./run.sh discovery run \
  --ratings DiscoveryLab/data/raw/ml-25m/ratings.csv \
  --movies DiscoveryLab/data/raw/ml-25m/movies.csv \
  --train-end 1514764800 \
  --validation-end 1546300800 \
  --test-end 1572566400 \
  --max-users 2000 --epochs 24 --dimensions 24 \
  --k 10 --candidates 100 \
  --output DiscoveryLab/outputs/movielens_first_run
```

These example dates are not a verified evaluation recommendation. The program rejects empty windows. `--max-users` samples whole users with a fixed seed and keeps all their timestamps. Omit it to use all supplied users. Ratings are streamed into numeric arrays. No full users-by-catalog negative matrix is created.

MovieLens 25M at full scale has not been benchmarked here. Training remains CPU/single-machine, uses in-memory interactions, and uses exact item scoring. Measure memory and runtime on a bounded subset first.

## Evaluation semantics

- Historical data is strictly before the cutoff. Future windows include their start and exclude their end.
- Positives use rating >= 4. Relevance targets are unique per user.
- Catalog availability is approximated by historical observation. Future-only items and watched targets are counted separately.
- Users without an eligible positive are counted and excluded from Recall/NDCG averages.
- Warm/cold and short/long-history slices are reported where present.
- Recall uses the full eligible target set. NDCG uses binary gains for recommendation.
- Candidate recall distinguishes retrieval loss from final ranking loss.
- Paired bootstrap NDCG deltas versus popularity use matching users.
- User-bootstrap intervals assume independent users. These metrics reflect offline preference prediction. They cannot establish causal impact.

## Artifacts

`REPORT.md`, `metrics.json`, `per_user.csv`, `manifest.json`, and `model/{model.json,embeddings.npz}`.


The generated reports and trained models remain local. To load a model from the CSV example, run the following commands from the repository root.

```sh
./run.sh recommend --model DiscoveryLab/outputs/movielens_first_run/model --user 1
./run.sh serve --discovery DiscoveryLab/outputs/movielens_first_run
```

## Optional catalog metadata

If the catalog includes a director, the ranker adds the share of the user's liked movies with that director. Unknown directors contribute zero matches. The default candidate sources remain collaborative scores, genre and popularity. When film languages are available, use the browser filter or pass `--film-language Korean` with a matching model in the recommendation command. The language filter runs before retrieval and applies to both returning and cold-start users.
