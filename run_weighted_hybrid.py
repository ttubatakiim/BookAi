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
from src.hybrid import weighted_rrf

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"

BATCH = 128
TOP_K = 10

COLS = [
    "precision@10",
    "recall@10",
    "ndcg@10"
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int, default=0
    )

    parser.add_argument(
        "--candidates", type=int, default=100
    )

    parser.add_argument(
        "--rank-constant", type=float, default=60
    )

    parser.add_argument(
        "--weights", nargs="+", type=float,
        default=[0, 0.25, 0.5, 0.75, 1]
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("Invalid limit")

    if args.candidates < TOP_K:
        parser.error("Candidates must be >= 10")

    if (
        not np.isfinite(args.rank_constant)
        or args.rank_constant <= 0
    ):
        parser.error("Invalid rank constant")

    weights = sorted(set(args.weights))

    if any(not 0 <= w <= 1 for w in weights):
        parser.error("Invalid model weight")

    start = time.perf_counter()

    print("Loading validation data...", flush=True)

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
        w: [] for w in weights
    }

    coverage = {
        w: set() for w in weights
    }

    fusion_seconds = {
        w: 0.0 for w in weights
    }

    recommendations = {
        w: 0 for w in weights
    }

    cf_seconds = 0.0
    als_seconds = 0.0

    setup_seconds = (
        time.perf_counter() - start
    )

    print("Matrix shape:", matrix.shape)
    print("Users:", len(eligible))
    print("Candidate depth:", args.candidates)
    print("Rank constant:", args.rank_constant)
    print("Weights:", weights)

    evaluation_start = time.perf_counter()

    with threadpool_limits(limits=4):

        for offset in range(
            0, len(eligible), BATCH
        ):

            batch = np.asarray(
                eligible[offset:offset+BATCH]
            )

            t0 = time.perf_counter()

            cf_candidates = cf.recommend_batch(
                batch, args.candidates
            )

            cf_seconds += (
                time.perf_counter() - t0
            )

            t0 = time.perf_counter()

            scores = P[batch] @ Q.T

            als_candidates = [
                top_k_indices(
                    scores[j],
                    matrix[u].indices,
                    args.candidates
                ).tolist()
                for j, u in enumerate(batch)
            ]

            als_seconds += (
                time.perf_counter() - t0
            )

            for j, u in enumerate(batch):

                seen = set(
                    matrix[u].indices
                )

                cf_items = cf_candidates[j]
                als_items = als_candidates[j]

                assert not (
                    seen & set(cf_items)
                )

                assert not (
                    seen & set(als_items)
                )

                actual = relevant[users[u]]

                for w in weights:

                    t0 = time.perf_counter()

                    selected = weighted_rrf(
                        cf_items,
                        als_items,
                        weight=w,
                        rank_constant=args.rank_constant,
                        k=TOP_K
                    )

                    fusion_seconds[w] += (
                        time.perf_counter() - t0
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

                    if w == 0:
                        assert selected == als_items[:TOP_K]

                    if w == 1:
                        assert selected == cf_items[:TOP_K]

                    predicted = books[
                        selected
                    ].tolist()

                    coverage[w].update(
                        predicted
                    )

                    recommendations[w] += len(
                        predicted
                    )

                    results[w].append([
                        users[u],
                        len(seen),
                        *metrics(
                            predicted,
                            actual,
                            TOP_K
                        )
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

    suffix = (
        "_smoke" if args.limit > 0 else ""
    )

    prefix = (
        f"weighted_hybrid_validation"
        f"_c{args.candidates}"
        f"_rc{args.rank_constant:g}"
    )

    summaries = []

    for w in weights:

        result = pd.DataFrame(
            results[w],
            columns=[
                "user_id",
                "train_count",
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

        name = (
            f"{prefix}_w{w:g}{suffix}"
        )

        result.to_csv(
            OUT / f"{name}_metrics.csv",
            index=False
        )

        groups.to_csv(
            OUT / f"{name}_groups.csv"
        )

        summary = {
            "experiment": (
                "EXP-009" if w == 0.5
                else "EXP-010"
            ),
            "model": "Weighted_RRF",
            "stage": "validation",
            "cf_weight": w,
            "als_weight": 1-w,
            "rank_constant": args.rank_constant,
            "candidates": args.candidates,
            "users": len(result),
            **result[COLS].mean().to_dict(),
            "recommendations": recommendations[w],
            "unique_books": len(coverage[w]),
            "catalog_size": len(books),
            "catalog_coverage": (
                len(coverage[w]) / len(books)
            ),
            "fusion_seconds": fusion_seconds[w]
        }

        summaries.append(summary)

        print(f"\nCF WEIGHT: {w}")
        print(result[COLS].mean())

        print("Unique books:", len(coverage[w]))

        print(
            "Coverage:",
            f"{summary['catalog_coverage']:.2%}"
        )

        print("\nGROUP ANALYSIS")
        print(groups)

    comparison = pd.DataFrame(
        summaries
    ).sort_values(
        [
            "ndcg@10",
            "recall@10",
            "precision@10",
            "cf_weight"
        ],
        ascending=[
            False, False, False, True
        ]
    ).reset_index(drop=True)

    comparison.to_csv(
        OUT / f"{prefix}{suffix}_comparison.csv",
        index=False
    )

    comparison.head(1).to_csv(
        OUT / f"{prefix}{suffix}_best.csv",
        index=False
    )

    timing = {
        "setup_seconds": setup_seconds,
        "cf_candidate_seconds": cf_seconds,
        "als_candidate_seconds": als_seconds,
        "evaluation_seconds": evaluation_seconds,
        "total_runtime_seconds": (
            time.perf_counter() - start
        )
    }

    pd.DataFrame([timing]).to_csv(
        OUT / f"{prefix}{suffix}_timing.csv",
        index=False
    )

    print("\nWEIGHT COMPARISON")

    print(
        comparison[
            [
                "cf_weight",
                "als_weight",
                *COLS,
                "unique_books",
                "catalog_coverage"
            ]
        ].to_string(index=False)
    )

    best = comparison.iloc[0]

    print("\nBEST CONFIGURATION")
    print(best.to_string())

    print("\nTIMING")
    print(pd.Series(timing))

    print("\nSeen item exclusion: PASS")
    print("Duplicate recommendation check: PASS")
    print("Recommendation length check: PASS")

    if 0 in weights and 1 in weights:
        print("Endpoint ranking preservation: PASS")

    print("WEIGHTED HYBRID COMPLETED")


if __name__ == "__main__":
    main()
