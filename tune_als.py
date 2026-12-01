import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"

experiments = [
    ("EXP-007A", 32, 40, 0.1, 10),
    ("EXP-007B", 32, 10, 0.1, 10),
    ("EXP-007C", 32, 1, 0.1, 10),
    ("EXP-007D", 32, 40, 1.0, 10),
    ("EXP-007E", 32, 40, 10.0, 10),
    ("EXP-007F", 64, 40, 0.1, 10),
    ("EXP-007G", 16, 40, 0.1, 10),
    ("EXP-007H", 32, 40, 0.1, 20),
    ("EXP-007I", 64, 1, 0.1, 10),
]

results = []
total_start = time.perf_counter()

for experiment, factors, alpha, reg, iterations in experiments:

    prefix = (
        f"implicit_als_validation_f{factors}"
        f"_i{iterations}_r{reg}_a{alpha}"
    )

    summary_path = OUT / f"{prefix}_summary.csv"

    float_prefix = (
        f"implicit_als_validation_f{factors}"
        f"_i{iterations}_r{float(reg)}_a{float(alpha)}"
    )

    float_summary_path = OUT / f"{float_prefix}_summary.csv"

    if not summary_path.exists():
        summary_path = float_summary_path

    print("\n" + "=" * 65, flush=True)
    print("EXPERIMENT:", experiment, flush=True)
    print(
        f"Factors={factors}, Alpha={alpha}, "
        f"Reg={reg}, Iterations={iterations}",
        flush=True
    )
    print("=" * 65, flush=True)

    if summary_path.exists():

        print(
            "Existing result found. Reusing.",
            flush=True
        )

    else:

        command = [
            sys.executable,
            str(ROOT / "run_implicit_als.py"),
            "--factors", str(factors),
            "--alpha", str(alpha),
            "--reg", str(reg),
            "--iterations", str(iterations),
            "--stage", "validation"
        ]

        subprocess.run(
            command,
            cwd=ROOT,
            check=True
        )

    row = pd.read_csv(summary_path).iloc[0].to_dict()

    assert row["stage"] == "validation"
    assert int(row["users"]) == 53008
    assert int(row["factors"]) == factors
    assert int(row["iterations"]) == iterations
    assert float(row["regularization"]) == reg
    assert float(row["alpha"]) == alpha

    row["experiment"] = experiment

    results.append(row)

    partial = pd.DataFrame(results)

    partial.to_csv(
        OUT / "als_hyperparameter_results.csv",
        index=False
    )

    print("\nCURRENT RESULT", flush=True)

    print(
        partial[[
            "experiment",
            "precision@10",
            "recall@10",
            "ndcg@10"
        ]].to_string(index=False),
        flush=True
    )

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    ["ndcg@10", "recall@10", "precision@10", "experiment"],
    ascending=[False, False, False, True]
).reset_index(drop=True)

results_df.to_csv(
    OUT / "als_hyperparameter_results.csv",
    index=False
)

best = results_df.iloc[0]

best.to_frame().T.to_csv(
    OUT / "als_best_configuration.csv",
    index=False
)

columns = [
    "experiment",
    "factors",
    "alpha",
    "regularization",
    "iterations",
    "precision@10",
    "recall@10",
    "ndcg@10",
    "runtime_seconds"
]

print("\nFINAL MODEL COMPARISON")
print(results_df[columns].to_string(index=False))

print("\nBEST VALIDATION CONFIGURATION")
print(best[columns].to_string())

reference = results_df[
    results_df.experiment == "EXP-007A"
].iloc[0]

improvement = (
    best["ndcg@10"] /
    reference["ndcg@10"] - 1
) * 100

print(
    "\nNDCG improvement over reference:",
    round(improvement, 2),
    "%"
)

plot_dir = OUT / "figures"
plot_dir.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(12, 6))

plot_data = results_df.set_index("experiment")[
    ["precision@10", "recall@10", "ndcg@10"]
]

plot_data.plot(kind="bar", ax=ax)

ax.set_title("Implicit ALS Hyperparameter Comparison")
ax.set_ylabel("Metric Value")
ax.set_xlabel("Experiment")
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

fig.savefig(
    plot_dir / "als_hyperparameter_comparison.png",
    dpi=200
)

plt.close(fig)

print("\nTotal experiment runner seconds:",
      round(time.perf_counter() - total_start, 2))

print("HYPERPARAMETER EXPERIMENTS COMPLETED")


