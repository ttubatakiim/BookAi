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

MODELS = [
    "cosine_cf",
    "implicit_als",
    "adaptive_hybrid",
    "weighted_hybrid",
    "adaptive_weighted_balanced",
    "adaptive_weighted_optimized"
]


def get_weights(count):

    return {
        "cosine_cf": 1.0,
        "implicit_als": 0.0,
        "adaptive_hybrid": (
            1.0 if count <= 50 else 0.0
        ),
        "weighted_hybrid": 0.75,
        "adaptive_weighted_balanced":
            select_weight(count, 50, 1.0, 0.5),
        "adaptive_weighted_optimized":
            select_weight(count, 75, 0.75, 0.5)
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

    train = pd.read_csv(OUT / "train.csv")
    test = pd.read_csv(OUT / "test.csv")

    assert len(train) == 4802569
    assert len(test) == 1173910

    keys = ["user_id", "book_id"]

    assert not train.duplicated(keys).any()
    assert not test.duplicated(keys).any()

    assert train[keys].merge(
        test[keys], on=keys
    ).empty

    print("Train/test separation: PASS")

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
        "implicit_als_test_f64_i10"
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

    counts = np.diff(matrix.indptr)

    item_popularity = matrix.getnnz(axis=0)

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

    assert len(eligible) == 53344
    assert (counts[eligible] > 0).all()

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
        name: [] for name in MODELS
    }

    coverage = {
        name: set() for name in MODELS
    }

    popularity_sum = {
        name: 0.0 for name in MODELS
    }

    recommendation_count = {
        name: 0 for name in MODELS
    }

    fusion_seconds = {
        name: 0.0 for name in MODELS
    }

    cf_seconds = 0.0
    als_seconds = 0.0

    suffix = (
        "_smoke" if args.limit > 0 else ""
    )

    rec_files = {}

    for name in MODELS:

        rec_files[name] = OUT / (
            f"final_test_{name}{suffix}"
            "_recommendations.csv"
        )

    setup_seconds = (
        time.perf_counter() - start
    )

    print("Users:", len(eligible))
    print("Catalog:", len(books))
    print("Models:", len(MODELS))

    evaluation_start = time.perf_counter()

    with threadpool_limits(limits=4):

        for offset in range(
            0, len(eligible), BATCH
        ):

            batch = np.asarray(
                eligible[offset:offset+BATCH]
            )

            rec_rows = {
                name: [] for name in MODELS
            }

            t0 = time.perf_counter()

            cf_candidates = cf.recommend_batch(
                batch, CANDIDATES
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
                    CANDIDATES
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

                count = int(counts[u])

                actual = relevant[users[u]]

                weights = get_weights(count)

                for name in MODELS:

                    weight = weights[name]

                    t0 = time.perf_counter()

                    if weight == 1:

                        selected = (
                            cf_candidates[j][:TOP_K]
                        )

                    elif weight == 0:

                        selected = (
                            als_candidates[j][:TOP_K]
                        )

                    else:

                        selected = weighted_rrf(
                            cf_candidates[j],
                            als_candidates[j],
                            weight=weight,
                            rank_constant=RANK_CONSTANT,
                            k=TOP_K
                        )

                    fusion_seconds[name] += (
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

                    predicted = books[
                        selected
                    ].tolist()

                    coverage[name].update(
                        predicted
                    )

                    popularity_sum[name] += (
                        item_popularity[selected].sum()
                    )

                    recommendation_count[name] += (
                        len(predicted)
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

                        rec_rows[name].append([
                            users[u],
                            weight,
                            rank,
                            book_id
                        ])

            for name in MODELS:

                pd.DataFrame(
                    rec_rows[name],
                    columns=[
                        "user_id",
                        "cf_weight",
                        "rank",
                        "book_id"
                    ]
                ).to_csv(
                    rec_files[name],
                    index=False,
                    mode="w" if offset == 0 else "a",
                    header=offset == 0
                )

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

    for name in MODELS:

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

        prefix = f"final_test_{name}{suffix}"

        result.to_csv(
            OUT / f"{prefix}_metrics.csv",
            index=False
        )

        groups.to_csv(
            OUT / f"{prefix}_groups.csv"
        )

        summary = {
            "experiment": "EXP-012C",
            "model": name,
            "stage": "test",
            "users": len(result),
            **result[COLS].mean().to_dict(),
            "recommendations":
                recommendation_count[name],
            "unique_books": len(coverage[name]),
            "catalog_size": len(books),
            "catalog_coverage":
                len(coverage[name]) / len(books),
            "average_recommendation_popularity":
                popularity_sum[name] /
                recommendation_count[name],
            "fusion_seconds":
                fusion_seconds[name]
        }

        summaries.append(summary)

        pd.DataFrame([summary]).to_csv(
            OUT / f"{prefix}_summary.csv",
            index=False
        )

        print("\nMODEL:", name)
        print(result[COLS].mean())

        print("\nGROUP ANALYSIS")
        print(groups)

        print(
            "Unique books:",
            len(coverage[name])
        )

        print(
            "Coverage:",
            f"{summary['catalog_coverage']:.2%}"
        )

        print(
            "Average recommendation popularity:",
            round(
                summary[
                    "average_recommendation_popularity"
                ],
                2
            )
        )

    comparison = pd.DataFrame(
        summaries
    ).sort_values(
        "ndcg@10",
        ascending=False
    )

    comparison.to_csv(
        OUT / (
            f"final_hybrid{suffix}_comparison.csv"
        ),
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
        OUT / (
            f"final_hybrid{suffix}_timing.csv"
        ),
        index=False
    )

    print("\nFINAL MODEL COMPARISON")

    print(
        comparison[
            [
                "model",
                *COLS,
                "unique_books",
                "catalog_coverage",
                "average_recommendation_popularity"
            ]
        ].to_string(index=False)
    )

    print("\nTIMING")
    print(pd.Series(timing))

    print("\nSeen item exclusion: PASS")
    print("Duplicate recommendation check: PASS")
    print("Recommendation length check: PASS")
    print("FINAL HYBRID EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
