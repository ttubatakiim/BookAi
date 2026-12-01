from pathlib import Path
import pandas as pd
from src.baseline import popularity, evaluate

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"

train = pd.read_csv(OUT / "fit.csv")
test = pd.read_csv(OUT / "validation.csv")

metrics_cols = [
    "precision@10",
    "recall@10",
    "ndcg@10"
]

rankings = {
    "Bayesian_Weighted_Rating": popularity(train),

    "Interaction_Popularity":
        train.groupby("book_id").size()
        .reset_index(name="count")
        .sort_values(
            ["count", "book_id"],
            ascending=[False, True]
        ).book_id.tolist(),

    "Positive_Interaction_Popularity":
        train[train.rating >= 4]
        .groupby("book_id").size()
        .reset_index(name="count")
        .sort_values(
            ["count", "book_id"],
            ascending=[False, True]
        ).book_id.tolist()
}

summary = []
groups = []

for name, ranking in rankings.items():
    print("\nRunning:", name, flush=True)

    result = evaluate(train, test, ranking)
    result.to_csv(
        OUT / f"{name}_validation_metrics.csv",
        index=False
    )

    row = result[metrics_cols].mean().to_dict()
    row["model"] = name
    row["users"] = len(result)
    summary.append(row)

    result["group"] = pd.cut(
        result.train_count,
        [0, 20, 50, float("inf")],
        labels=["1-20", "21-50", "51+"]
    )

    grouped = result.groupby(
        "group", observed=True
    )[metrics_cols].mean().reset_index()

    grouped["model"] = name
    groups.append(grouped)

    print(row, flush=True)

comparison = pd.DataFrame(summary)
comparison.to_csv(
    OUT / "popularity_validation_comparison.csv",
    index=False
)

pd.concat(groups).to_csv(
    OUT / "popularity_validation_groups.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

print("\nDATA AUDIT")
print("Train ratings:", len(train))
print("Test ratings:", len(test))
print("Train users:", train.user_id.nunique())
print("Test users:", test.user_id.nunique())
print("Eligible test users:",
      test[test.rating >= 4].user_id.nunique())
print("Overlap:", len(train.merge(
    test, on=["user_id", "book_id"]
)))

