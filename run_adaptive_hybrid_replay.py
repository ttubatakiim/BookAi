import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.hybrid import select_model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"

COLS = [
    "precision@10",
    "recall@10",
    "ndcg@10"
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threshold",
        type=int,
        default=50
    )

    args = parser.parse_args()

    start = time.perf_counter()

    cf = pd.read_csv(
        OUT / "user_cf_cosine_validation_metrics.csv"
    )

    als = pd.read_csv(
        OUT / (
            "implicit_als_validation_f64_i10"
            "_r0.1_a1.0_metrics.csv"
        )
    )

    print("CF users:", len(cf))
    print("ALS users:", len(als))

    assert cf.user_id.is_unique
    assert als.user_id.is_unique

    assert set(cf.user_id) == set(als.user_id)

    merged = cf.merge(
        als,
        on="user_id",
        suffixes=("_cf", "_als"),
        validate="one_to_one"
    )

    assert len(merged) == 53008

    assert (
        merged.train_count_cf ==
        merged.train_count_als
    ).all()

    assert (merged.train_count_cf > 0).all()

    for col in COLS:

        for model in ["cf", "als"]:

            values = merged[
                f"{col}_{model}"
            ].to_numpy()

            assert np.isfinite(values).all()
            assert ((values >= 0) & (values <= 1)).all()

    print("User alignment: PASS")
    print("Train count alignment: PASS")
    print("Metric validity: PASS")

    result = pd.DataFrame({
        "user_id": merged.user_id,
        "train_count": merged.train_count_cf
    })

    result["selected_model"] = [
        select_model(count, args.threshold)
        for count in result.train_count
    ]

    use_cf = result.selected_model == "cosine_cf"

    for col in COLS:

        result[col] = np.where(
            use_cf,
            merged[f"{col}_cf"],
            merged[f"{col}_als"]
        )

    result["group"] = pd.cut(
        result.train_count,
        [0, 20, 50, float("inf")],
        labels=["1-20", "21-50", "51+"]
    )

    groups = result.groupby(
        "group", observed=True
    )[COLS].agg(["mean", "count"])

    routing = result.groupby(
        "selected_model"
    )[COLS].agg(["mean", "count"])

    prefix = (
        f"adaptive_hybrid_replay_validation"
        f"_t{args.threshold}"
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

    comparison = pd.DataFrame([
        {
            "model": "Cosine_CF",
            **cf[COLS].mean().to_dict()
        },
        {
            "model": "Optimized_Implicit_ALS",
            **als[COLS].mean().to_dict()
        },
        {
            "model": "Adaptive_Hybrid_Replay",
            **result[COLS].mean().to_dict()
        }
    ])

    comparison.to_csv(
        OUT / f"{prefix}_comparison.csv",
        index=False
    )

    summary = result[COLS].mean().to_dict()

    summary.update({
        "experiment": "EXP-008A",
        "model": "Adaptive_Hybrid_Replay",
        "stage": "validation",
        "threshold": args.threshold,
        "users": len(result),
        "cf_users": int(use_cf.sum()),
        "als_users": int((~use_cf).sum()),
        "runtime_seconds": (
            time.perf_counter() - start
        )
    })

    pd.DataFrame([summary]).to_csv(
        OUT / f"{prefix}_summary.csv",
        index=False
    )

    print("\nMODEL ROUTING")
    print(result.selected_model.value_counts())

    print("\nADAPTIVE HYBRID RESULTS")
    print(result[COLS].mean())

    print("\nGROUP ANALYSIS")
    print(groups)

    print("\nROUTING ANALYSIS")
    print(routing)

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nNDCG improvement over CF:",
          round(
              (summary["ndcg@10"] /
               cf["ndcg@10"].mean() - 1) * 100,
              2
          ), "%")

    print("NDCG improvement over ALS:",
          round(
              (summary["ndcg@10"] /
               als["ndcg@10"].mean() - 1) * 100,
              2
          ), "%")

    print("\nAnalysis seconds:",
          round(summary["runtime_seconds"], 4))

    print("ADAPTIVE HYBRID REPLAY COMPLETED")


if __name__ == "__main__":
    main()
