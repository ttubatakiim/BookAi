from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.recommendation_service import (
    RecommendationService,
    MODEL_NAMES
)

OUT = Path("reports")

SEED = 42


def main():

    start = perf_counter()

    service = RecommendationService.from_reports()

    reference = pd.read_csv(
        OUT / "final_test_cosine_cf_metrics.csv"
    )

    rng = np.random.default_rng(SEED)

    selected = set()

    print("SAMPLE DISTRIBUTION")

    groups = {
        "1-20": reference.train_count <= 20,
        "21-50": (
            (reference.train_count > 20)
            & (reference.train_count <= 50)
        ),
        "51+": reference.train_count > 50
    }

    for name, mask in groups.items():

        pool = reference.loc[
            mask, "user_id"
        ].to_numpy()

        sample = rng.choice(
            pool,
            size=min(30, len(pool)),
            replace=False
        )

        selected.update(
            map(int, sample)
        )

        print(name, ":", len(sample))

    # Check routing boundaries explicitly.

    for count in [20, 21, 50, 51, 75, 76]:

        pool = reference.loc[
            reference.train_count == count,
            "user_id"
        ].to_numpy()

        sample = rng.choice(
            pool,
            size=min(5, len(pool)),
            replace=False
        )

        selected.update(
            map(int, sample)
        )

        print(
            "Boundary", count,
            ":", len(sample)
        )

    users = sorted(selected)

    print("\nUnique sampled users:", len(users))

    summaries = []

    for model in MODEL_NAMES:

        print(
            "\nVERIFYING:", model,
            flush=True
        )

        saved = pd.read_csv(
            OUT /
            f"final_test_{model}_recommendations.csv"
        )

        saved = saved[
            saved.user_id.isin(users)
        ].sort_values(
            ["user_id", "rank"]
        )

        expected = (
            saved.groupby("user_id")
            .book_id
            .apply(list)
            .to_dict()
        )

        matches = 0
        mismatches = 0

        for user_id in users:

            result = service.recommend(
                user_id,
                model=model,
                k=10
            )

            actual = result["book_ids"]

            if actual == expected[user_id]:

                matches += 1

            else:

                mismatches += 1

                print(
                    "Mismatch:",
                    user_id,
                    "Expected:",
                    expected[user_id],
                    "Actual:",
                    actual
                )

        summaries.append({
            "model": model,
            "users": len(users),
            "exact_matches": matches,
            "mismatches": mismatches,
            "match_rate": matches / len(users)
        })

        print("Exact matches:", matches)
        print("Mismatches:", mismatches)

    result = pd.DataFrame(summaries)

    result.to_csv(
        OUT /
        "recommendation_service_verification.csv",
        index=False
    )

    print("\nSERVICE REGRESSION RESULTS")

    print(result.to_string(index=False))

    print(
        "\nTotal comparisons:",
        int(result.users.sum())
    )

    print(
        "Total matches:",
        int(result.exact_matches.sum())
    )

    print(
        "Total mismatches:",
        int(result.mismatches.sum())
    )

    print(
        "Runtime seconds:",
        round(perf_counter() - start, 4)
    )

    assert result.mismatches.sum() == 0

    print("SERVICE REGRESSION PASSED")


if __name__ == "__main__":
    main()
