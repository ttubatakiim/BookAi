import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "reports"

MODELS = [
    "cosine_cf",
    "implicit_als",
    "adaptive_hybrid",
    "weighted_hybrid",
    "adaptive_weighted_balanced",
    "adaptive_weighted_optimized"
]

K = 10
EXPECTED_USERS = 53344
EXPECTED_BOOKS = 10000
EXPECTED_TRAIN = 4802569
EXPECTED_TEST = 1173910

METRICS = [
    "precision@10",
    "recall@10",
    "ndcg@10"
]


def load_ratings(name):

    df = pd.read_csv(
        OUT / f"{name}.csv",
        usecols=[
            "user_id",
            "book_id",
            "rating"
        ]
    )

    assert not df.duplicated(
        ["user_id", "book_id"]
    ).any()

    assert df.rating.between(1, 5).all()

    return df


def pairs(df):

    return pd.MultiIndex.from_frame(
        df[["user_id", "book_id"]]
    )


def main():

    start = time.perf_counter()

    checks = []

    def passed(name):

        checks.append({
            "check": name,
            "status": "PASS"
        })

        print(name + ": PASS", flush=True)

    train = load_ratings("train")
    test = load_ratings("test")

    assert len(train) == EXPECTED_TRAIN
    assert len(test) == EXPECTED_TEST

    passed("Train and test row counts")

    train_pairs = pairs(train)
    test_pairs = pairs(test)

    assert len(
        train_pairs.intersection(test_pairs)
    ) == 0

    passed("Train-test separation")

    fit = load_ratings("fit")
    validation = load_ratings("validation")

    assert len(fit) == 4345954
    assert len(validation) == 456615

    assert len(
        pairs(fit).intersection(
            pairs(validation)
        )
    ) == 0

    passed("Fit-validation separation")

    columns = [
        "user_id",
        "book_id",
        "rating"
    ]

    reconstructed = pd.concat(
        [fit, validation],
        ignore_index=True
    )

    reconstructed = reconstructed.sort_values(
        columns
    ).reset_index(drop=True)

    original = train.sort_values(
        columns
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        reconstructed,
        original,
        check_exact=True
    )

    passed("Fit plus validation equals train")

    del fit, validation
    del reconstructed, original

    relevant = test[
        test.rating >= 4
    ][["user_id", "book_id"]]

    relevant_counts = relevant.groupby(
        "user_id"
    ).size()

    eligible = relevant_counts.index

    assert len(eligible) == EXPECTED_USERS

    passed("Eligible user count")

    train_counts = train.groupby(
        "user_id"
    ).size()

    books = pd.Index(
        train.book_id.unique()
    )

    assert len(books) == EXPECTED_BOOKS

    discounts = 1.0 / np.log2(
        np.arange(2, K + 2)
    )

    ideal_dcg = np.concatenate(
        [[0.0], np.cumsum(discounts)]
    )

    model_results = []
    total_recommendations = 0

    for model in MODELS:

        print(
            "\nVERIFYING:", model,
            flush=True
        )

        metrics = pd.read_csv(
            OUT / f"final_test_{model}_metrics.csv"
        ).sort_values(
            "user_id"
        ).reset_index(drop=True)

        rec = pd.read_csv(
            OUT /
            f"final_test_{model}_recommendations.csv"
        )

        assert len(metrics) == EXPECTED_USERS
        assert metrics.user_id.is_unique

        assert np.array_equal(
            metrics.user_id.to_numpy(),
            eligible.to_numpy()
        )

        assert np.array_equal(
            metrics.train_count.to_numpy(),
            train_counts.reindex(
                metrics.user_id
            ).to_numpy()
        )

        passed(model + " user alignment")

        assert len(rec) == EXPECTED_USERS * K

        assert not rec.duplicated(
            ["user_id", "book_id"]
        ).any()

        assert not rec.duplicated(
            ["user_id", "rank"]
        ).any()

        assert rec["rank"].between(
            1, K
        ).all()

        assert (
            rec.groupby("user_id").size() == K
        ).all()

        assert np.array_equal(
            np.sort(rec.user_id.unique()),
            eligible.to_numpy()
        )

        assert rec.book_id.isin(books).all()

        passed(model + " recommendation structure")

        assert len(
            pairs(rec).intersection(
                train_pairs
            )
        ) == 0

        passed(model + " seen-item exclusion")

        # Recalculate metrics using saved
        # recommendations and relevant test books.

        matched = rec.merge(
            relevant.assign(hit=1),
            on=["user_id", "book_id"],
            how="left",
            validate="many_to_one"
        )

        matched["hit"] = (
            matched.hit.fillna(0)
            .astype(np.int8)
        )

        matched["dcg"] = (
            matched.hit.to_numpy()
            * discounts[
                matched["rank"].to_numpy() - 1
            ]
        )

        computed = matched.groupby(
            "user_id", sort=True
        ).agg(
            hits=("hit", "sum"),
            dcg=("dcg", "sum")
        )

        rel_count = relevant_counts.reindex(
            computed.index
        ).to_numpy()

        computed["precision@10"] = (
            computed.hits / K
        )

        computed["recall@10"] = (
            computed.hits / rel_count
        )

        computed["ndcg@10"] = (
            computed.dcg.to_numpy()
            / ideal_dcg[
                np.minimum(rel_count, K)
            ]
        )

        expected = metrics[METRICS].to_numpy(
            dtype=np.float64
        )

        actual = computed[METRICS].to_numpy(
            dtype=np.float64
        )

        max_difference = float(
            np.abs(actual - expected).max()
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0,
            atol=1e-10
        )

        passed(model + " metric reconstruction")

        unique_books = rec.book_id.nunique()

        popularity = train.groupby(
            "book_id"
        ).size()

        arp = rec.book_id.map(
            popularity
        ).mean()

        coverage = unique_books / EXPECTED_BOOKS

        model_results.append({
            "model": model,
            "users": len(metrics),
            "recommendations": len(rec),
            "precision@10":
                computed["precision@10"].mean(),
            "recall@10":
                computed["recall@10"].mean(),
            "ndcg@10":
                computed["ndcg@10"].mean(),
            "unique_books": unique_books,
            "catalog_coverage": coverage,
            "average_recommendation_popularity": arp,
            "max_metric_difference": max_difference,
            "status": "PASS"
        })

        print(
            "Maximum metric difference:",
            max_difference
        )

        total_recommendations += len(rec)

        del rec, matched, computed, metrics

    assert total_recommendations == (
        len(MODELS) * EXPECTED_USERS * K
    )

    passed("Total recommendation count")

    result = pd.DataFrame(model_results)

    result.to_csv(
        OUT / "final_verification_results.csv",
        index=False
    )

    pd.DataFrame(checks).to_csv(
        OUT / "final_verification_checks.csv",
        index=False
    )

    runtime = time.perf_counter() - start

    print("\nFINAL VERIFICATION RESULTS")
    print(result.to_string(index=False))

    print("\nPassed checks:", len(checks))
    print("Verified models:", len(MODELS))
    print("Verified recommendations:",
          total_recommendations)
    print("Verification seconds:",
          round(runtime, 4))

    print("FINAL VERIFICATION COMPLETED")


if __name__ == "__main__":
    main()
