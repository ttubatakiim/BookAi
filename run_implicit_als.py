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
parser.add_argument("--alpha", type=float, default=40)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--stage", choices=["validation", "test"],
                    default="validation")
args = parser.parse_args()

start = time.perf_counter()
rng = np.random.default_rng(42)

if args.stage == "validation":
    train_file = "fit.csv"
    eval_file = "validation.csv"
else:
    train_file = "train.csv"
    eval_file = "test.csv"

print("Stage:", args.stage, flush=True)
print("Loading data...", flush=True)

train = pd.read_csv(OUT / train_file)
test = pd.read_csv(OUT / eval_file)

users = np.sort(train.user_id.unique())
books = np.sort(train.book_id.unique())

row = np.searchsorted(users, train.user_id)
col = np.searchsorted(books, train.book_id)

R = csr_matrix(
    (train.rating.to_numpy(dtype=np.float32),
     (row, col)),
    shape=(len(users), len(books))
)

positive = train[train.rating >= 4]

pr = np.searchsorted(users, positive.user_id)
pc = np.searchsorted(books, positive.book_id)

C = csr_matrix(
    (np.ones(len(positive), dtype=np.float32),
     (pr, pc)),
    shape=R.shape
)

CT = C.T.tocsr()

F = args.factors
REG = args.reg
ALPHA = args.alpha
BATCH = 128
TOP_K = 10

X = rng.normal(
    0, 0.01, (len(users), F)
).astype(np.float32)

Y = rng.normal(
    0, 0.01, (len(books), F)
).astype(np.float32)

identity = np.eye(F, dtype=np.float32)

def update_factors(matrix, fixed):

    gram = fixed.T @ fixed
    base = gram + REG * identity

    output = np.zeros(
        (matrix.shape[0], F),
        dtype=np.float32
    )

    for i in range(matrix.shape[0]):

        a, b = matrix.indptr[i:i+2]
        ids = matrix.indices[a:b]

        if len(ids) == 0:
            continue

        V = fixed[ids]

        A = base + ALPHA * (V.T @ V)
        rhs = (1 + ALPHA) * V.sum(axis=0)

        output[i] = solve(
            A,
            rhs,
            assume_a="pos",
            check_finite=False
        )

    return output

def calculate_objective(X, Y):

    xf = X.astype(np.float64)
    yf = Y.astype(np.float64)

    gx = xf.T @ xf
    gy = yf.T @ yf

    total = float(np.sum(gx * gy))

    for offset in range(0, len(pr), 50000):

        stop = offset + 50000

        prediction = np.einsum(
            "ij,ij->i",
            xf[pr[offset:stop]],
            yf[pc[offset:stop]]
        )

        correction = (
            (1 + ALPHA) * (1 - prediction)**2
            - prediction**2
        )

        total += float(correction.sum())

    penalty = REG * (
        np.sum(xf**2) + np.sum(yf**2)
    )

    return total + penalty

print("Matrix shape:", R.shape)
print("Total observed ratings:", R.nnz)
print("Positive interactions:", C.nnz)
print("Factors:", F)
print("Iterations:", args.iterations)
print("Regularization:", REG)
print("Alpha:", ALPHA)

history = []
training_start = time.perf_counter()

with threadpool_limits(limits=1):

    for iteration in range(args.iterations):

        iteration_start = time.perf_counter()

        X = update_factors(C, Y)
        Y = update_factors(CT, X)

        assert np.isfinite(X).all()
        assert np.isfinite(Y).all()

        objective = calculate_objective(X, Y)

        elapsed = (
            time.perf_counter() - iteration_start
        )

        history.append({
            "iteration": iteration + 1,
            "objective": objective,
            "seconds": elapsed
        })

        print(
            f"Iteration {iteration+1}/{args.iterations} "
            f"Objective: {objective:.4f} "
            f"Time: {elapsed:.2f}s",
            flush=True
        )

training_seconds = (
    time.perf_counter() - training_start
)

user_map = {
    u: i for i, u in enumerate(users)
}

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

print("Evaluating users:", len(eligible))

results = []
evaluation_start = time.perf_counter()

with threadpool_limits(limits=4):

    for offset in range(0, len(eligible), BATCH):

        batch = np.asarray(
            eligible[offset:offset+BATCH]
        )

        scores = X[batch] @ Y.T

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

        completed = min(
            offset+BATCH, len(eligible)
        )

        if offset % (BATCH*10) == 0 or completed == len(eligible):

            print(
                f"Evaluation: {completed}/{len(eligible)} "
                f"({completed/len(eligible):.1%})",
                flush=True
            )

evaluation_seconds = (
    time.perf_counter() - evaluation_start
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

suffix = (
    f"_{args.stage}_f{F}"
    f"_i{args.iterations}"
    f"_r{REG}_a{ALPHA}"
    + ("_smoke" if args.limit > 0 else "")
)

prefix = "implicit_als" + suffix

result.to_csv(
    OUT / f"{prefix}_metrics.csv",
    index=False
)

pd.DataFrame(history).to_csv(
    OUT / f"{prefix}_training.csv",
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
    OUT / f"{prefix}_groups.csv"
)

runtime = time.perf_counter() - start

summary = result[cols].mean().to_dict()

summary.update({
    "model": "Implicit_ALS",
    "stage": args.stage,
    "users": len(result),
    "factors": F,
    "iterations": args.iterations,
    "regularization": REG,
    "alpha": ALPHA,
    "positive_interactions": C.nnz,
    "objective": history[-1]["objective"],
    "training_seconds": training_seconds,
    "evaluation_seconds": evaluation_seconds,
    "runtime_seconds": runtime
})

pd.DataFrame([summary]).to_csv(
    OUT / f"{prefix}_summary.csv",
    index=False
)

np.savez_compressed(
    OUT / f"{prefix}_factors.npz",
    P=X, Q=Y, users=users, books=books
)

print("\nIMPLICIT ALS RESULTS")
print(result[cols].mean())

print("\nGROUP ANALYSIS")
print(grouped)

print("\nTraining seconds:",
      round(training_seconds, 2))

print("Evaluation seconds:",
      round(evaluation_seconds, 2))

print("Total runtime seconds:",
      round(runtime, 2))
