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

from src.baseline import metrics
from src.user_cf import UserBasedCF
from src.ranking import top_k_indices
from src.hybrid import weighted_rrf, select_weight

OUT = Path(__file__).resolve().parent / "reports"

BATCH = 128
TOP_K = 10
CANDIDATES = 100
RANK_CONSTANT = 60

COLS = [
    "precision@10",
    "recall@10",
    "ndcg@10"
]

CONFIGS = {
    "reference_t50": (50, 1.0, 0.5),
    "optimized": (75, 0.75, 0.5)
}


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int, default=0
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("Invalid limit.")

    start = time.perf_counter()

    train = pd.read_csv(OUT / "fit.csv")
    test = pd.read_csv(OUT / "validation.csv")

    users = np.sort(train.user_id.unique())
    books = np.sort(train.book_id.unique())

    user_map = {
        u: i for i, u in enumerate(users)
    }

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

    factor_file = OUT / (
        "implicit_als_validation_f64_i10"
        "_r0.1_a1.0_factors.npz"
    )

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

    assert P.shape == (len(users), 64)
    assert Q.shape == (len(books), 64)
    assert np.isfinite(P).all()
    assert np.isfinite(Q).all()

    print("Factor alignment: PASS")

    cf = UserBasedCF(
        matrix, neighbors=30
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

        eligible = sorted(
            rng.choice(
                eligible,
                size=min(
                    args.limit,
                    len(eligible)
                ),
                replace=False
            ).tolist()
        )

    results = {
        name: [] for name in CONFIGS
    }

    recommendations = {
        name: [] for name in CONFIGS
    }

    coverage = {
        name: set() for name in CONFIGS
    }

    counts = np.diff(matrix.indptr)

    assert (counts[eligible] > 0).all()

    setup_seconds = (
        time.perf_counter() - start
    )

    print("Users:", len(eligible))
    print("Configurations:", CONFIGS)

    evaluation_start = time.perf_counter()

    with threadpool_limits(limits=4):

        for offset in range(
            0, len(eligible), BATCH
        ):

            batch = np.asarray(
                eligible[offset:offset+BATCH]
            )

            cf_candidates = cf.recommend_batch(
                batch, CANDIDATES
            )

            scores = P[batch] @ Q.T

            als_candidates = [
                top_k_indices(
                    scores[j],
                    matrix[u].indices,
                    CANDIDATES
                ).tolist()
                for j, u in enumerate(batch)
            ]

            for j, u in enumerate(batch):

                seen = set(
                    matrix[u].indices
                )

                actual = relevant[users[u]]

                count = int(counts[u])

                for name, config in CONFIGS.items():

                    threshold, lw, hw = config

                    weight = select_weight(
                        count,
                        threshold,
                        lw,
                        hw
                    )

                    selected = weighted_rrf(
                        cf_candidates[j],
                        als_candidates[j],
                        weight=weight,
                        rank_constant=RANK_CONSTANT,
                        k=TOP_K
                    )

                    assert len(selected) == len(
                        set(selected)
                    )

                    assert not (
                        seen & set(selected)
                    )

                    assert len(selected) == min(
                        TOP_K,
                        len(books) - len(seen)
                    )

                    predicted = books[
                        selected
                    ].tolist()

                    coverage[name].update(
                        predicted
                    )

                    results[name].append([
                        users[u],
                        count,
                        weight,
                        *metrics(
                            predicted,
                            actual,
                            TOP_K
                        )
                    ])

                    for rank, book_id in enumerate(
                        predicted, start=1
                    ):

                        recommendations[name].append([
                            users[u],
                            weight,
                            rank,
                            book_id
                        ])

            completed = min(
                offset+BATCH,
                len(eligible)
            )

            if (
                offset % (BATCH*10) == 0
                or completed == len(eligible)
            ):

                print(
                    f"Progress: {completed}/"
                    f"{len(eligible)} "
                    f"({completed/len(eligible):.1%})",
                    flush=True
                )

    evaluation_seconds = (
        time.perf_counter()
        - evaluation_start
    )

    summaries = []

    suffix = (
        "_smoke" if args.limit > 0 else ""
    )

    for name, config in CONFIGS.items():

        threshold, lw, hw = config

        result = pd.DataFrame(
            results[name],
            columns=[
                "user_id",
                "train_count",
                "cf_weight",
                *COLS
            ]
        )

        result["group"] = pd.cut(
            result.train_count,
            [0,20,50,float("inf")],
            labels=["1-20","21-50","51+"]
        )

        groups = result.groupby(
            "group", observed=True
        )[COLS].agg(["mean","count"])

        prefix = (
            f"adaptive_weighted_live"
            f"_{name}{suffix}"
        )

        result.to_csv(
            OUT / f"{prefix}_metrics.csv",
            index=False
        )

        groups.to_csv(
            OUT / f"{prefix}_groups.csv"
        )

        pd.DataFrame(
            recommendations[name],
            columns=[
                "user_id",
                "cf_weight",
                "rank",
                "book_id"
            ]
        ).to_csv(
            OUT / f"{prefix}_recommendations.csv",
            index=False
        )

        summary = {
            "experiment": "EXP-011B",
            "configuration": name,
            "stage": "validation",
            "threshold": threshold,
            "low_cf_weight": lw,
            "high_cf_weight": hw,
            "users": len(result),
            **result[COLS].mean().to_dict(),
            "recommendations": len(
                recommendations[name]
            ),
            "unique_books": len(coverage[name]),
            "catalog_size": len(books),
            "catalog_coverage": (
                len(coverage[name]) / len(books)
            )
        }

        summaries.append(summary)

        pd.DataFrame([summary]).to_csv(
            OUT / f"{prefix}_summary.csv",
            index=False
        )

        print("\nCONFIGURATION:", name)
        print(result[COLS].mean())

        print("\nGROUP ANALYSIS")
        print(groups)

        print("\nWEIGHT DISTRIBUTION")
        print(result.cf_weight.value_counts())

        print("Recommendations:",
              len(recommendations[name]))

        print("Unique books:",
              len(coverage[name]))

        print("Coverage:",
              f"{summary['catalog_coverage']:.2%}")

    comparison = pd.DataFrame(summaries)

    comparison.to_csv(
        OUT / (
            "adaptive_weighted_live"
            f"{suffix}_comparison.csv"
        ),
        index=False
    )

    timing = {
        "setup_seconds": setup_seconds,
        "evaluation_seconds": evaluation_seconds,
        "total_runtime_seconds": (
            time.perf_counter() - start
        )
    }

    pd.DataFrame([timing]).to_csv(
        OUT / (
            "adaptive_weighted_live"
            f"{suffix}_timing.csv"
        ),
        index=False
    )

    print("\nMODEL COMPARISON")

    print(
        comparison[
            [
                "configuration",
                *COLS,
                "unique_books",
                "catalog_coverage"
            ]
        ].to_string(index=False)
    )

    print("\nTIMING")
    print(pd.Series(timing))

    print("Seen item exclusion: PASS")
    print("Duplicate recommendation check: PASS")
    print("Recommendation length check: PASS")

    print("ADAPTIVE WEIGHTED COMPLETED")


if __name__ == "__main__":
    main()
