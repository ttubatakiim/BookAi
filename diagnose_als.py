import numpy as np
import pandas as pd

from pathlib import Path

OUT = Path("reports")

model = np.load(
    OUT / "als_f32_i10_r0.1_factors.npz"
)

P = model["P"]
Q = model["Q"]
users = model["users"]
books = model["books"]

train = pd.read_csv(OUT / "train.csv")
test = pd.read_csv(OUT / "test.csv")

print("USER FACTORS:", P.shape)
print("BOOK FACTORS:", Q.shape)

print("P finite:", np.isfinite(P).all())
print("Q finite:", np.isfinite(Q).all())

def inspect_predictions(name, data):

    sample = data.sample(
        n=min(100000, len(data)),
        random_state=42
    )

    u = np.searchsorted(users, sample.user_id)
    b = np.searchsorted(books, sample.book_id)

    pred = np.einsum(
        "ij,ij->i", P[u], Q[b]
    )

    rmse = np.sqrt(
        np.mean((pred - sample.rating.to_numpy())**2)
    )

    print("\n", name)
    print(pd.Series(pred).describe())
    print("RMSE:", rmse)
    print("Above 5:", np.mean(pred > 5))
    print("Below 1:", np.mean(pred < 1))

inspect_predictions("TRAIN SAMPLE", train)
inspect_predictions("TEST SAMPLE", test)

seen = train.groupby("user_id").book_id.agg(set).to_dict()

rng = np.random.default_rng(42)

sample_users = rng.choice(
    len(users), size=128, replace=False
)

top_scores = []
recommended_books = []

for u in sample_users:

    scores = P[u] @ Q.T

    history = seen.get(users[u], set())

    mask = np.isin(books, list(history))

    scores[mask] = -np.inf

    top = np.argsort(-scores)[:10]

    top_scores.extend(scores[top])
    recommended_books.extend(books[top])

print("\nTOP-10 SCORE DISTRIBUTION")
print(pd.Series(top_scores).describe())

print("\nMOST RECOMMENDED BOOKS")
print(pd.Series(recommended_books).value_counts().head(10))

print("\nRECOMMENDED SCORES ABOVE 5:",
      np.mean(np.array(top_scores) > 5))

