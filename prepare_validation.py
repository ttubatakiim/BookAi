from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("reports")
rng = np.random.default_rng(42)

data = pd.read_csv(OUT / "train.csv")

train_parts = []
validation_parts = []

for _, group in data.groupby("user_id", sort=True):
    indices = rng.permutation(len(group))

    n = min(
        len(group) - 1,
        max(1, int(len(group) * 0.1))
    )

    validation_parts.append(group.iloc[indices[:n]])
    train_parts.append(group.iloc[indices[n:]])

fit = pd.concat(train_parts, ignore_index=True)
validation = pd.concat(validation_parts, ignore_index=True)

fit.to_csv(OUT / "fit.csv", index=False)
validation.to_csv(OUT / "validation.csv", index=False)

print("Original train:", len(data))
print("Fit ratings:", len(fit))
print("Validation ratings:", len(validation))
print("Fit users:", fit.user_id.nunique())
print("Validation users:", validation.user_id.nunique())
print("Eligible validation users:",
      validation[validation.rating >= 4].user_id.nunique())

overlap = fit.merge(
    validation, on=["user_id", "book_id"]
)

print("Overlap:", len(overlap))

assert len(overlap) == 0
assert len(fit) + len(validation) == len(data)

print("VALIDATION SPLIT OK")
