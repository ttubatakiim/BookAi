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
from threadpoolctl import threadpool_limits

from src.user_cf import UserBasedCF
from src.ranking import top_k_indices
from src.hybrid import weighted_rrf, select_weight

OUT = Path(__file__).resolve().parent / "reports"

SEED = 42
TOP_K = 10
CANDIDATES = 100
RANK_CONSTANT = 60
THREADS = 4

MODELS = [
    "cosine_cf",
    "implicit_als",
    "adaptive_hybrid",
    "weighted_hybrid",
    "adaptive_weighted_balanced",
    "adaptive_weighted_optimized"
]


def rss_mb():

    try:
        import psutil
        return psutil.Process().memory_info().rss / 1024**2
    except ImportError:
        return float("nan")


def get_weight(model, count):

    if model == "cosine_cf":
        return 1.0

    if model == "implicit_als":
        return 0.0

    if model == "adaptive_hybrid":
        return 1.0 if count <= 50 else 0.0

    if model == "weighted_hybrid":
        return 0.75

    if model == "adaptive_weighted_balanced":
        return select_weight(
            count, 50, 1.0, 0.5
        )

    if model == "adaptive_weighted_optimized":
        return select_weight(
            count, 75, 0.75, 0.5
        )

    raise ValueError("Unknown model")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--users", type=int, default=256
    )

    parser.add_argument(
        "--repeats", type=int, default=3
    )

    args = parser.parse_args()

    if args.users < 1 or args.repeats < 1:
        parser.error("Invalid benchmark settings.")

    start = time.perf_counter()

    initial_rss = rss_mb()

    train = pd.read_csv(OUT / "train.csv")

    users = np.sort(train.user_id.unique())
    books = np.sort(train.book_id.unique())

    row = np.searchsorted(
        users, train.user_id
    )

    col = np.searchsorted(
        books, train.book_id
    )

    matrix = csr_matrix(
        (
            train.rating.to_numpy(
                dtype=np.float32
            ),
            (row, col)
        ),
        shape=(len(users), len(books))
    )

    counts = np.diff(matrix.indptr)

    factor_file = OUT / (
        "implicit_als_test_f64_i10"
        "_r0.1_a1.0_factors.npz"
    )

    data_seconds = time.perf_counter() - start

    t0 = time.perf_counter()

    with np.load(
        factor_file, allow_pickle=False
    ) as factors:

        P = factors["P"]
        Q = factors["Q"]

        assert np.array_equal(
            users, factors["users"]
        )

        assert np.array_equal(
            books, factors["books"]
        )

    als_load_seconds = time.perf_counter() - t0

    assert P.shape == (len(users), 64)
    assert Q.shape == (len(books), 64)

    assert np.isfinite(P).all()
    assert np.isfinite(Q).all()

    t0 = time.perf_counter()

    cf = UserBasedCF(
        matrix, neighbors=30
    )

    cf_setup_seconds = time.perf_counter() - t0

    eligible = pd.read_csv(
        OUT / "final_test_cosine_cf_metrics.csv",
        usecols=["user_id"]
    ).user_id.to_numpy()

    rng = np.random.default_rng(SEED)

    sampled_users = rng.choice(
        eligible,
        size=min(args.users, len(eligible)),
        replace=False
    )

    sample = np.searchsorted(
        users, sampled_users
    )

    assert np.array_equal(
        users[sample], sampled_users
    )

    assert (counts[sample] > 0).all()

    del train, row, col

    setup_rss = rss_mb()

    def recommend(model, batch):

        batch = np.asarray(
            batch, dtype=np.int64
        )

        weights = [
            get_weight(model, counts[u])
            for u in batch
        ]

        result = [None] * len(batch)

        cf_pos = [
            j for j, w in enumerate(weights)
            if w > 0
        ]

        als_pos = [
            j for j, w in enumerate(weights)
            if w < 1
        ]

        cf_lists = {}
        als_lists = {}

        if cf_pos:

            candidates = cf.recommend_batch(
                batch[cf_pos], CANDIDATES
            )

            cf_lists = dict(
                zip(cf_pos, candidates)
            )

        if als_pos:

            scores = P[batch[als_pos]] @ Q.T

            for j, pos in enumerate(als_pos):

                u = batch[pos]

                als_lists[pos] = top_k_indices(
                    scores[j],
                    matrix[u].indices,
                    CANDIDATES
                ).tolist()

        for j, w in enumerate(weights):

            if w == 1:

                result[j] = cf_lists[j][:TOP_K]

            elif w == 0:

                result[j] = als_lists[j][:TOP_K]

            else:

                result[j] = weighted_rrf(
                    cf_lists[j],
                    als_lists[j],
                    weight=w,
                    rank_constant=RANK_CONSTANT,
                    k=TOP_K
                )

        return result

    def validate(batch, recommendations):

        for u, rec in zip(batch, recommendations):

            seen = set(matrix[u].indices)

            assert len(rec) == min(
                TOP_K, len(books) - len(seen)
            )

            assert len(rec) == len(set(rec))
            assert not (seen & set(rec))

    summaries = []
    raw_latency = []

    print("Factor alignment: PASS")
    print("Sample users:", len(sample))
    print("Repeats:", args.repeats)
    print("Threads:", THREADS)

    with threadpool_limits(limits=THREADS):

        for model in MODELS:

            print(
                "\nBENCHMARK:", model,
                flush=True
            )

            # Warm-up

            for u in sample[:8]:
                recommend(model, [u])

            recommend(model, sample[:128])

            latencies = []
            batch_times = []

            # Single-user latency

            for repeat in range(args.repeats):

                for u in sample:

                    t0 = time.perf_counter()

                    rec = recommend(
                        model, [u]
                    )

                    elapsed = (
                        time.perf_counter() - t0
                    ) * 1000

                    validate([u], rec)

                    latencies.append(elapsed)

                    raw_latency.append({
                        "model": model,
                        "repeat": repeat + 1,
                        "user_id": users[u],
                        "train_count": counts[u],
                        "latency_ms": elapsed
                    })

            # Batch throughput

            for repeat in range(args.repeats):

                total_seconds = 0.0

                for offset in range(
                    0, len(sample), 128
                ):

                    batch = sample[
                        offset:offset+128
                    ]

                    t0 = time.perf_counter()

                    rec = recommend(
                        model, batch
                    )

                    total_seconds += (
                        time.perf_counter() - t0
                    )

                    validate(batch, rec)

                batch_times.append(
                    total_seconds
                )

            latency = np.asarray(latencies)

            mean_batch = np.mean(batch_times)

            summary = {
                "model": model,
                "users": len(sample),
                "repeats": args.repeats,
                "single_requests": len(latency),
                "mean_latency_ms": latency.mean(),
                "median_latency_ms": np.median(latency),
                "p95_latency_ms": np.percentile(latency, 95),
                "min_latency_ms": latency.min(),
                "max_latency_ms": latency.max(),
                "mean_batch_seconds": mean_batch,
                "batch_users_per_second":
                    len(sample) / mean_batch
            }

            summaries.append(summary)

            print(pd.Series(summary).to_string())
            print("Recommendation integrity: PASS")

    result = pd.DataFrame(summaries)

    result.to_csv(
        OUT / "performance_benchmark_summary.csv",
        index=False
    )

    latency_df = pd.DataFrame(raw_latency)

    latency_df.to_csv(
        OUT / "performance_benchmark_latency_metrics.csv",
        index=False
    )

    # Latency by user activity group

    latency_df["group"] = pd.cut(
        latency_df.train_count,
        [0, 20, 50, float("inf")],
        labels=["1-20", "21-50", "51+"]
    )

    groups = latency_df.groupby(
        ["model", "group"],
        observed=True
    ).agg(
        requests=("latency_ms", "size"),
        unique_users=("user_id", "nunique"),
        mean_latency_ms=("latency_ms", "mean"),
        median_latency_ms=("latency_ms", "median"),
        p95_latency_ms=(
            "latency_ms",
            lambda x: x.quantile(0.95)
        )
    ).reset_index()

    groups.to_csv(
        OUT / "performance_benchmark_groups.csv",
        index=False
    )

    matrix_mb = (
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    ) / 1024**2

    resources = {
        "experiment": "EXP-016",
        "seed": SEED,
        "threads": THREADS,
        "users": len(sample),
        "repeats": args.repeats,
        "data_setup_seconds": data_seconds,
        "als_factor_load_seconds": als_load_seconds,
        "cf_setup_seconds": cf_setup_seconds,
        "als_factor_file_mb":
            factor_file.stat().st_size / 1024**2,
        "als_factor_arrays_mb":
            (P.nbytes + Q.nbytes) / 1024**2,
        "csr_matrix_mb": matrix_mb,
        "initial_rss_mb": initial_rss,
        "setup_rss_mb": setup_rss,
        "final_rss_mb": rss_mb(),
        "total_runtime_seconds":
            time.perf_counter() - start
    }

    pd.DataFrame([resources]).to_csv(
        OUT / "performance_benchmark_resources.csv",
        index=False
    )

    print("\nPERFORMANCE COMPARISON")

    print(
        result[
            [
                "model",
                "mean_latency_ms",
                "median_latency_ms",
                "p95_latency_ms",
                "batch_users_per_second"
            ]
        ].sort_values(
            "median_latency_ms"
        ).to_string(index=False)
    )

    print("\nSAMPLE GROUP DISTRIBUTION")

    print(
        pd.cut(
            counts[sample],
            [0,20,50,float("inf")],
            labels=["1-20","21-50","51+"]
        ).value_counts()
    )

    print("\nRESOURCE ANALYSIS")

    print(pd.Series(resources).to_string())

    print("\nPERFORMANCE BENCHMARK COMPLETED")


if __name__ == "__main__":
    main()
