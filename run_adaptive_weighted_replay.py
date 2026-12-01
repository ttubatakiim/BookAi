import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.hybrid import select_weight

OUT = Path(__file__).resolve().parent / "reports"

COLS = [
    "precision@10",
    "recall@10",
    "ndcg@10"
]

WEIGHTS = [0, 0.25, 0.5, 0.75, 1]

THRESHOLDS = [
    10, 20, 30, 40, 50,
    60, 75, 100, 150, 200
]


def main():

    start = time.perf_counter()

    datasets = {}
    reference = None

    for w in WEIGHTS:

        file = OUT / (
            f"weighted_hybrid_validation"
            f"_c100_rc60_w{w:g}_metrics.csv"
        )

        df = pd.read_csv(file)

        assert df.user_id.is_unique

        df = df.sort_values(
            "user_id"
        ).reset_index(drop=True)

        if reference is None:

            reference = df[
                ["user_id", "train_count"]
            ].copy()

        else:

            pd.testing.assert_frame_equal(
                reference,
                df[["user_id", "train_count"]],
                check_exact=True
            )

        values = df[COLS].to_numpy()

        assert np.isfinite(values).all()
        assert ((values >= 0) & (values <= 1)).all()

        datasets[w] = values

    assert len(reference) == 53008

    counts = reference.train_count.to_numpy()

    assert (counts > 0).all()

    print("User alignment: PASS")
    print("Train count alignment: PASS")
    print("Metric validity: PASS")

    configurations = []

    for threshold in THRESHOLDS:

        low = counts <= threshold

        for lw in WEIGHTS:

            for hw in WEIGHTS:

                combined = np.where(
                    low[:, None],
                    datasets[lw],
                    datasets[hw]
                )

                configurations.append({
                    "threshold": threshold,
                    "low_cf_weight": lw,
                    "high_cf_weight": hw,
                    "low_users": int(low.sum()),
                    "high_users": int((~low).sum()),
                    **dict(zip(
                        COLS,
                        combined.mean(axis=0)
                    ))
                })

    comparison = pd.DataFrame(
        configurations
    ).sort_values(
        [
            "ndcg@10",
            "recall@10",
            "precision@10",
            "threshold",
            "low_cf_weight",
            "high_cf_weight"
        ],
        ascending=[
            False, False, False,
            True, True, True
        ]
    ).reset_index(drop=True)

    comparison.to_csv(
        OUT / "adaptive_weighted_replay_comparison.csv",
        index=False
    )

    comparison.head(1).to_csv(
        OUT / "adaptive_weighted_replay_best.csv",
        index=False
    )

    best = comparison.iloc[0]

    configurations_to_save = [
        ("reference_t50", 50, 1.0, 0.5),
        (
            "optimized",
            int(best.threshold),
            float(best.low_cf_weight),
            float(best.high_cf_weight)
        )
    ]

    for name, threshold, lw, hw in configurations_to_save:

        result = reference.copy()

        result["cf_weight"] = [
            select_weight(
                int(c), threshold, lw, hw
            )
            for c in counts
        ]

        combined = np.where(
            (counts <= threshold)[:, None],
            datasets[lw],
            datasets[hw]
        )

        result[COLS] = combined

        result["group"] = pd.cut(
            result.train_count,
            [0, 20, 50, float("inf")],
            labels=["1-20", "21-50", "51+"]
        )

        grouped = result.groupby(
            "group", observed=True
        )[COLS].agg(["mean", "count"])

        result.to_csv(
            OUT / (
                f"adaptive_weighted_replay"
                f"_{name}_metrics.csv"
            ),
            index=False
        )

        grouped.to_csv(
            OUT / (
                f"adaptive_weighted_replay"
                f"_{name}_groups.csv"
            )
        )

        print("\nCONFIGURATION:", name)
        print("Threshold:", threshold)
        print("Low CF weight:", lw)
        print("High CF weight:", hw)

        print(result[COLS].mean())

        print("\nGROUP ANALYSIS")
        print(grouped)

    print("\nTOP 10 CONFIGURATIONS")

    print(
        comparison.head(10).to_string(
            index=False
        )
    )

    print("\nBEST CONFIGURATION")
    print(best.to_string())

    print("\nConfigurations:", len(comparison))

    print(
        "Analysis seconds:",
        round(time.perf_counter() - start, 4)
    )

    print("ADAPTIVE WEIGHTED REPLAY COMPLETED")


if __name__ == "__main__":
    main()
