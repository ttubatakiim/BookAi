import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ttest_rel, wilcoxon

OUT = Path(__file__).resolve().parent / "reports"

SEED = 42
BOOTSTRAP_ITERATIONS = 2000
ALPHA = 0.05

TARGET = "adaptive_weighted_optimized"

COMPARATORS = [
    "cosine_cf",
    "implicit_als",
    "adaptive_hybrid",
    "weighted_hybrid",
    "adaptive_weighted_balanced"
]

METRICS = [
    "precision@10",
    "recall@10",
    "ndcg@10"
]


def holm_adjust(p_values):

    p = np.asarray(p_values, dtype=float)

    order = np.argsort(p)

    adjusted = np.maximum.accumulate(
        p[order] * (
            len(p) - np.arange(len(p))
        )
    )

    adjusted = np.minimum(adjusted, 1.0)

    result = np.empty_like(adjusted)
    result[order] = adjusted

    return result


def bootstrap_ci(differences):

    rng = np.random.default_rng(SEED)

    d = np.asarray(
        differences, dtype=np.float64
    )

    n = len(d)

    if np.all(d == d[0]):
        return d[0], d[0]

    estimates = np.empty(
        BOOTSTRAP_ITERATIONS,
        dtype=np.float64
    )

    for i in range(BOOTSTRAP_ITERATIONS):

        indices = rng.integers(
            0, n, size=n
        )

        estimates[i] = d[indices].mean()

    return np.quantile(
        estimates, [0.025, 0.975]
    )


def load_model(name):

    file = OUT / (
        f"final_test_{name}_metrics.csv"
    )

    df = pd.read_csv(file)

    assert df.user_id.is_unique

    df = df.sort_values(
        "user_id"
    ).reset_index(drop=True)

    assert len(df) == 53344

    values = df[METRICS].to_numpy()

    assert np.isfinite(values).all()

    assert (
        (values >= 0) &
        (values <= 1)
    ).all()

    return df


def compare(
    target,
    baseline,
    baseline_name,
    metric,
    group="all"
):

    x = target[metric].to_numpy(
        dtype=np.float64
    )

    y = baseline[metric].to_numpy(
        dtype=np.float64
    )

    d = np.round(x - y, 12)

    n = len(d)

    mean_difference = d.mean()
    std_difference = d.std(ddof=1)

    if np.all(d == 0):

        t_statistic = 0.0
        t_pvalue = 1.0
        w_statistic = 0.0
        w_pvalue = 1.0
        effect_size = 0.0

    else:

        t_result = ttest_rel(x, y)

        t_statistic = float(
            t_result.statistic
        )

        t_pvalue = float(
            t_result.pvalue
        )

        w_result = wilcoxon(
            d,
            zero_method="wilcox",
            alternative="two-sided"
        )

        w_statistic = float(
            w_result.statistic
        )

        w_pvalue = float(
            w_result.pvalue
        )

        effect_size = (
            mean_difference / std_difference
            if std_difference > 0
            else float("nan")
        )

    lower, upper = bootstrap_ci(d)

    wins = int((d > 0).sum())
    ties = int((d == 0).sum())
    losses = int((d < 0).sum())

    return {
        "target": TARGET,
        "comparator": baseline_name,
        "metric": metric,
        "group": group,
        "users": n,
        "target_mean": x.mean(),
        "comparator_mean": y.mean(),
        "mean_difference": mean_difference,
        "relative_improvement": (
            mean_difference / y.mean()
            if y.mean() != 0
            else float("nan")
        ),
        "ci95_lower": lower,
        "ci95_upper": upper,
        "paired_t_statistic": t_statistic,
        "paired_t_pvalue": t_pvalue,
        "wilcoxon_statistic": w_statistic,
        "wilcoxon_pvalue": w_pvalue,
        "cohen_dz": effect_size,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate": wins / n,
        "tie_rate": ties / n,
        "loss_rate": losses / n
    }


def adjust_results(df):

    df = df.copy()

    for metric in df.metric.unique():

        mask = df.metric == metric

        df.loc[
            mask,
            "paired_t_pvalue_holm"
        ] = holm_adjust(
            df.loc[
                mask,
                "paired_t_pvalue"
            ]
        )

        df.loc[
            mask,
            "wilcoxon_pvalue_holm"
        ] = holm_adjust(
            df.loc[
                mask,
                "wilcoxon_pvalue"
            ]
        )

    df["paired_t_significant"] = (
        df.paired_t_pvalue_holm < ALPHA
    )

    df["wilcoxon_significant"] = (
        df.wilcoxon_pvalue_holm < ALPHA
    )

    return df


def main():

    start = time.perf_counter()

    target = load_model(TARGET)

    results = []
    group_results = []

    groups = {
        "1-20": target.train_count <= 20,
        "21-50": (
            (target.train_count > 20) &
            (target.train_count <= 50)
        ),
        "51+": target.train_count > 50
    }

    for name in COMPARATORS:

        baseline = load_model(name)

        pd.testing.assert_frame_equal(
            target[["user_id", "train_count"]],
            baseline[["user_id", "train_count"]],
            check_exact=True
        )

        print(
            f"User alignment: {name}: PASS",
            flush=True
        )

        for metric in METRICS:

            print(
                f"Comparing {name}: {metric}",
                flush=True
            )

            results.append(
                compare(
                    target,
                    baseline,
                    name,
                    metric
                )
            )

        for group_name, mask in groups.items():

            print(
                f"Group analysis: {name}, "
                f"{group_name}",
                flush=True
            )

            group_results.append(
                compare(
                    target.loc[mask],
                    baseline.loc[mask],
                    name,
                    "ndcg@10",
                    group=group_name
                )
            )

    result = adjust_results(
        pd.DataFrame(results)
    )

    grouped = adjust_results(
        pd.DataFrame(group_results)
    )

    result.to_csv(
        OUT / "final_statistical_analysis.csv",
        index=False
    )

    grouped.to_csv(
        OUT / "final_statistical_groups.csv",
        index=False
    )

    primary = result[
        result.metric == "ndcg@10"
    ]

    primary.to_csv(
        OUT / "final_statistical_ndcg.csv",
        index=False
    )

    display_cols = [
        "comparator",
        "mean_difference",
        "ci95_lower",
        "ci95_upper",
        "paired_t_pvalue_holm",
        "wilcoxon_pvalue_holm",
        "cohen_dz"
    ]

    print("\nPRIMARY NDCG ANALYSIS")

    print(
        primary[display_cols]
        .to_string(index=False)
    )

    print("\nUSER-LEVEL WINS / TIES / LOSSES")

    print(
        primary[
            [
                "comparator",
                "wins",
                "ties",
                "losses",
                "win_rate"
            ]
        ].to_string(index=False)
    )

    print("\nGROUP ANALYSIS")

    print(
        grouped[
            [
                "comparator",
                "group",
                "users",
                "mean_difference",
                "ci95_lower",
                "ci95_upper",
                "paired_t_pvalue_holm"
            ]
        ].to_string(index=False)
    )

    runtime = time.perf_counter() - start

    pd.DataFrame([{
        "experiment": "EXP-014",
        "users": len(target),
        "overall_comparisons": len(result),
        "group_comparisons": len(grouped),
        "bootstrap_iterations":
            BOOTSTRAP_ITERATIONS,
        "seed": SEED,
        "alpha": ALPHA,
        "runtime_seconds": runtime
    }]).to_csv(
        OUT / "final_statistical_summary.csv",
        index=False
    )

    print("\nOverall comparisons:", len(result))
    print("Group comparisons:", len(grouped))
    print("Bootstrap iterations:",
          BOOTSTRAP_ITERATIONS)

    print("Analysis seconds:",
          round(runtime, 4))

    print("STATISTICAL ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
