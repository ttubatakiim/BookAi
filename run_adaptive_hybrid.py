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
from src.hybrid import AdaptiveHybrid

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
        "--threshold", type=int, default=50
    )

    parser.add_argument(
        "--limit", type=int, default=0
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit cannot be negative")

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

    print("Factor alignment: PASS")
    print("User factors:", P.shape)
    print("Item factors:", Q.shape)

    model = AdaptiveHybrid(
        matrix,
        P,
        Q,
        threshold=args.threshold,
        neighbors=30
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

    print("Evaluating users:", len(eligible))

    setup_seconds = time.perf_counter() - start

    results = []
    recommendations = []

    evaluation_start = time.perf_counter()

    with threadpool_limits(limits=4):

        for offset in range(
            0, len(eligible), BATCH
        ):

            batch = np.asarray(
                eligible[offset:offset+BATCH]
            )

            selected_batch = (
                model.recommend_batch(
                    batch, TOP_K
                )
            )

            for u, selected in zip(
                batch, selected_batch
            ):

                seen = set(
                    matrix[u].indices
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

                route = model.route(u)

                results.append([
                    users[u],
                    len(seen),
                    route,
                    *metrics(
                        predicted,
                        relevant[users[u]],
                        TOP_K
                    )
                ])

                for rank, book_id in enumerate(
                    predicted, start=1
                ):

                    recommendations.append([
                        users[u],
                        route,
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

    result = pd.DataFrame(
        results,
        columns=[
            "user_id",
            "train_count",
            "selected_model",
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

    routing = result.groupby(
        "selected_model"
    )[COLS].agg(["mean","count"])

    prefix = (
        f"adaptive_hybrid_live_validation"
        f"_t{args.threshold}"
        + ("_smoke" if args.limit > 0 else "")
    )

    result.to_csv(
        OUT / f"{prefix}_metrics.csv",
        index=False
    )

    groups.to_csv(
        OUT / f"{prefix}_groups.csv"
    )

    routing.to_csv(
        OUT / f"{prefix}_routing.csv"
    )

    pd.DataFrame(
        recommendations,
        columns=[
            "user_id",
            "selected_model",
            "rank",
            "book_id"
        ]
    ).to_csv(
        OUT / f"{prefix}_recommendations.csv",
        index=False
    )

    summary = result[COLS].mean().to_dict()

    summary.update({
        "experiment": "EXP-008B",
        "model": "Adaptive_Hybrid",
        "stage": "validation",
        "threshold": args.threshold,
        "users": len(result),
        "cf_users": int(
            (result.selected_model
             == "cosine_cf").sum()
        ),
        "als_users": int(
            (result.selected_model
             == "implicit_als").sum()
        ),
        "recommendations": len(recommendations),
        "setup_seconds": setup_seconds,
        "evaluation_seconds": evaluation_seconds,
        "runtime_seconds": (
            time.perf_counter() - start
        )
    })

    pd.DataFrame([summary]).to_csv(
        OUT / f"{prefix}_summary.csv",
        index=False
    )

    print("\nADAPTIVE HYBRID RESULTS")
    print(result[COLS].mean())

    print("\nGROUP ANALYSIS")
    print(groups)

    print("\nMODEL ROUTING")
    print(result.selected_model.value_counts())

    print("\nRecommendations:",
          len(recommendations))

    print("Setup seconds:",
          round(setup_seconds, 2))

    print("Evaluation seconds:",
          round(evaluation_seconds, 2))

    print("Total runtime:",
          round(summary["runtime_seconds"], 2))

    print("Seen item exclusion: PASS")
    print("Duplicate recommendation check: PASS")
    print("Recommendation length check: PASS")

    print("ADAPTIVE HYBRID COMPLETED")


if __name__ == "__main__":
    main()
