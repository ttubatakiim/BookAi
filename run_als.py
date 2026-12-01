import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from src.baseline import metrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"

parser = argparse.ArgumentParser()
parser.add_argument("--factors", type=int, default=32)
parser.add_argument("--iterations", type=int, default=10)
parser.add_argument("--reg", type=float, default=0.1)
parser.add_argument("--limit", type=int, default=0)
args = parser.parse_args()

start = time.perf_counter()
rng = np.random.default_rng(42)

print("Loading data...", flush=True)

train = pd.read_csv(OUT / "train.csv")
test = pd.read_csv(OUT / "test.csv")

users = np.sort(train.user_id.unique())
books = np.sort(train.book_id.unique())

row = np.searchsorted(users, train.user_id)
col = np.searchsorted(books, train.book_id)
ratings = train.rating.to_numpy(dtype=np.float32)

R = csr_matrix(
    (ratings, (row, col)),
    shape=(len(users), len(books))
)

RT = R.T.tocsr()

F = args.factors
REG = args.reg
TOP_K = 10
BATCH = 128

P = rng.normal(
    0, 0.1, (len(users), F)
).astype(np.float32)

Q = rng.normal(
    0, 0.1, (len(books), F)
).astype(np.float32)

identity = np.eye(F, dtype=np.float32)

def update_factors(matrix, fixed):
    result = np.zeros(
        (matrix.shape[0], F),
        dtype=np.float32
    )

    for i in range(matrix.shape[0]):
        a, b = matrix.indptr[i:i+2]

        ids = matrix.indices[a:b]
        values = matrix.data[a:b]

        if len(ids) == 0:
            continue

        V = fixed[ids]

        A = V.T @ V + REG * identity
        rhs = V.T @ values

        result[i] = solve(
            A, rhs,
            assume_a="pos",
            check_finite=False
        )

    return result

print("Matrix shape:", R.shape)
print("Training ratings:", R.nnz)
print("Factors:", F)
print("Iterations:", args.iterations)
print("Regularization:", REG)

train_start = time.perf_counter()
history = []

with threadpool_limits(limits=1):

    for iteration in range(args.iterations):

        iteration_start = time.perf_counter()

        P = update_factors(R, Q)
        Q = update_factors(RT, P)

        squared_error = 0.0

        for offset in range(0, len(row), 50000):
            stop = offset + 50000

            predicted = np.einsum(
                "ij,ij->i",
                P[row[offset:stop]],
                Q[col[offset:stop]]
            )

            error = predicted - ratings[offset:stop]

            squared_error += float(
                np.sum(error.astype(np.float64)**2)
            )

        rmse = np.sqrt(squared_error / len(train))

        objective = squared_error + REG * (
            np.sum(P.astype(np.float64)**2)
            + np.sum(Q.astype(np.float64)**2)
        )

        elapsed = time.perf_counter() - iteration_start

        history.append({
            "iteration": iteration + 1,
            "train_rmse": rmse,
            "objective": objective,
            "seconds": elapsed
        })

        print(
            f"Iteration {iteration+1}/{args.iterations} "
            f"RMSE: {rmse:.6f} "
            f"Objective: {objective:.2f} "
            f"Time: {elapsed:.2f}s",
            flush=True
        )

training_seconds = time.perf_counter() - train_start

print("Training completed.", flush=True)

user_map = {u: i for i, u in enumerate(users)}

relevant = (
    test[test.rating >= 4]
    .groupby("user_id").book_id
    .agg(set).to_dict()
)

eligible = [
    user_map[u] for u in relevant
    if u in user_map
]

if args.limit > 0:
    sample_rng = np.random.default_rng(42)
    eligible = sorted(sample_rng.choice(
        eligible,
        size=min(args.limit, len(eligible)),
        replace=False
    ).tolist())

results = []
eval_start = time.perf_counter()

with threadpool_limits(limits=4):

    for offset in range(0, len(eligible), BATCH):

        batch = np.asarray(
            eligible[offset:offset+BATCH]
        )

        scores = P[batch] @ Q.T

        for j, u in enumerate(batch):

            seen = R[u].indices
            scores[j, seen] = -np.inf

            candidates = np.flatnonzero(
                np.isfinite(scores[j])
            )

            order = np.lexsort(
                (candidates, -scores[j, candidates])
            )

            selected = candidates[order[:TOP_K]]

            predicted = books[selected].tolist()

            results.append([
                users[u],
                len(seen),
                *metrics(
                    predicted,
                    relevant[users[u]],
                    TOP_K
                )
            ])

        completed = min(offset+BATCH, len(eligible))

        if offset % (BATCH*10) == 0 or completed == len(eligible):
            print(
                f"Evaluation: {completed}/{len(eligible)} "
                f"({completed/len(eligible):.1%})",
                flush=True
            )

evaluation_seconds = time.perf_counter() - eval_start

cols = [
    "precision@10",
    "recall@10",
    "ndcg@10"
]

result = pd.DataFrame(
    results,
    columns=["user_id", "train_count", *cols]
)

suffix = (
    f"_f{F}_i{args.iterations}_r{REG}"
    + ("_smoke" if args.limit > 0 else "")
)

result.to_csv(
    OUT / f"als{suffix}_metrics.csv",
    index=False
)

pd.DataFrame(history).to_csv(
    OUT / f"als{suffix}_training.csv",
    index=False
)

result["group"] = pd.cut(
    result.train_count,
    [0,20,50,float("inf")],
    labels=["1-20","21-50","51+"]
)

grouped = result.groupby(
    "group", observed=True
)[cols].agg(["mean","count"])

grouped.to_csv(
    OUT / f"als{suffix}_groups.csv"
)

runtime = time.perf_counter() - start

summary = result[cols].mean().to_dict()

summary.update({
    "model": "Explicit_Regularized_ALS",
    "users": len(result),
    "factors": F,
    "iterations": args.iterations,
    "regularization": REG,
    "train_rmse": history[-1]["train_rmse"],
    "training_seconds": training_seconds,
    "evaluation_seconds": evaluation_seconds,
    "runtime_seconds": runtime
})

pd.DataFrame([summary]).to_csv(
    OUT / f"als{suffix}_summary.csv",
    index=False
)

np.savez_compressed(
    OUT / f"als{suffix}_factors.npz",
    P=P, Q=Q, users=users, books=books
)

print("\nALS RESULTS")
print(result[cols].mean())
print("\nGROUP ANALYSIS")
print(grouped)
print("\nTraining seconds:", round(training_seconds,2))
print("Evaluation seconds:", round(evaluation_seconds,2))
print("Total runtime seconds:", round(runtime,2))
