import numpy as np


def top_k_indices(scores, seen, k=10):

    if k < 0:
        raise ValueError("k must be non-negative.")

    scores = np.asarray(
        scores, dtype=np.float32
    ).copy()

    scores[np.asarray(seen, dtype=np.int64)] = -np.inf

    candidates = np.flatnonzero(
        np.isfinite(scores)
    )

    order = np.lexsort(
        (candidates, -scores[candidates])
    )

    return candidates[order[:k]]
