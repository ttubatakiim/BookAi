import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from src.baseline import metrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"

BATCH_SIZE = 128
NEIGHBORS = 30
TOP_K = 10

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=0)
args = parser.parse_args()

start = time.perf_counter()

print("Loading train and test data...", flush=True)

train = pd.read_csv(OUT / "train.csv")
test = pd.read_csv(OUT / "test.csv")

users = np.sort(train.user_id.unique())
books = np.sort(train.book_id.unique())

user_map = {u: i for i, u in enumerate(users)}

row = np.searchsorted(users, train.user_id)
col = np.searchsorted(books, train.book_id)

matrix = csr_matrix(
    (train.rating.to_numpy(dtype=np.float32),
     (row, col)),
    shape=(len(users), len(books))
)

centered = matrix.copy()

counts = np.diff(centered.indptr)

means = np.divide(
    np.asarray(centered.sum(axis=1)).ravel(),
    counts,
    out=np.zeros(len(users), dtype=np.float32),
    where=counts > 0
)

centered.data -= np.repeat(
    means, counts
).astype(np.float32)

centered.eliminate_zeros()

normalized = normalize(
    centered, norm="l2", axis=1
).tocsr()

positive = matrix.copy()
positive.data = (positive.data >= 4).astype(np.float32)
positive.eliminate_zeros()

normalized_t = normalized.T.tocsr()

fallback = np.argsort(
    -np.asarray(matrix.getnnz(axis=0)),
    kind="stable"
)

relevant = (
    test[test.rating >= 4]
    .groupby("user_id").book_id
    .agg(set).to_dict()
)

eligible = [
    user_map[u]
    for u in relevant
    if u in user_map
]

if args.limit > 0:
    rng = np.random.default_rng(42)
    eligible = sorted(rng.choice(
        eligible,
        size=min(args.limit, len(eligible)),
        replace=False
    ).tolist())

print("Matrix shape:", matrix.shape)
print("Nonzero entries:", matrix.nnz)
print("Matrix dtype:", matrix.dtype)
print("Neighbors:", NEIGHBORS)
print("Batch size:", BATCH_SIZE)
print("Evaluating users:", len(eligible))

results = []

for offset in range(0, len(eligible), BATCH_SIZE):

    batch = np.asarray(
        eligible[offset:offset + BATCH_SIZE]
    )

    similarities = (
        normalized[batch] @ normalized_t
    ).toarray()

    for j, u in enumerate(batch):

        sims = similarities[j]
        sims[u] = -np.inf

        k = min(NEIGHBORS, len(users) - 1)

        neighbors = np.argpartition(
            sims, -k
        )[-k:]

        neighbors = neighbors[
            sims[neighbors] > 0
        ]

        weights = sims[neighbors]

        scores = np.asarray(
            positive[neighbors].T @ weights
        ).ravel()

        seen = set(matrix[u].indices)

        scores[list(seen)] = -np.inf

        candidates = np.flatnonzero(
            scores > 0
        )

        order = np.lexsort(
            (candidates, -scores[candidates])
        )

        selected = candidates[
            order[:TOP_K]
        ].tolist()

        excluded = seen | set(selected)

        for b in fallback:
            if len(selected) >= TOP_K:
                break
            if b not in excluded:
                selected.append(int(b))
                excluded.add(int(b))

        predicted = books[selected].tolist()

        actual = relevant[users[u]]

        results.append([
            users[u],
            len(seen),
            *metrics(predicted, actual, TOP_K)
        ])

    completed = min(
        offset + BATCH_SIZE,
        len(eligible)
    )

    if offset % (BATCH_SIZE * 10) == 0 or completed == len(eligible):
        elapsed = time.perf_counter() - start
        print(
            f"Progress: {completed}/{len(eligible)} "
            f"({completed / len(eligible):.1%}) "
            f"Elapsed: {elapsed:.1f}s",
            flush=True
        )

cols = [
    "precision@10",
    "recall@10",
    "ndcg@10"
]

result = pd.DataFrame(
    results,
    columns=["user_id", "train_count", *cols]
)

suffix = "_smoke" if args.limit > 0 else ""

result.to_csv(
    OUT / f"user_cf_centered{suffix}_metrics.csv",
    index=False
)

result["group"] = pd.cut(
    result.train_count,
    [0, 20, 50, float("inf")],
    labels=["1-20", "21-50", "51+"]
)

grouped = result.groupby(
    "group", observed=True
)[cols].agg(["mean", "count"])

grouped.to_csv(
    OUT / f"user_cf_centered{suffix}_groups.csv"
)

elapsed = time.perf_counter() - start

print("\nUSER-BASED CF RESULTS")
print(result[cols].mean())
print("\nGROUP ANALYSIS")
print(grouped)
print("\nRuntime seconds:", round(elapsed, 2))

summary = result[cols].mean().to_dict()
summary.update({
    "model": "User_CF_Mean_Centered",
    "users": len(result),
    "neighbors": NEIGHBORS,
    "batch_size": BATCH_SIZE,
    "runtime_seconds": elapsed
})

pd.DataFrame([summary]).to_csv(
    OUT / f"user_cf_centered{suffix}_summary.csv",
    index=False
)

