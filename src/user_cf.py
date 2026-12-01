import numpy as np

from sklearn.preprocessing import normalize


class UserBasedCF:

    def __init__(self, matrix, neighbors=30):

        if neighbors < 1:
            raise ValueError(
                "Neighbors must be at least 1."
            )

        self.matrix = matrix.tocsr()
        self.neighbors = neighbors

        self.normalized = normalize(
            self.matrix,
            norm="l2",
            axis=1
        ).tocsr()

        self.normalized_t = (
            self.normalized.T.tocsr()
        )

        self.positive = self.matrix.copy()

        self.positive.data = (
            self.positive.data >= 4
        ).astype(np.float32)

        self.positive.eliminate_zeros()

        self.fallback = np.argsort(
            -np.asarray(
                self.matrix.getnnz(axis=0)
            ),
            kind="stable"
        )

    def similarities(self, batch):

        return (
            self.normalized[batch]
            @ self.normalized_t
        ).toarray()

    def recommend_from_similarities(
        self, user_index, similarities, k=10
    ):

        if k < 0:
            raise ValueError(
                "k must be non-negative."
            )

        sims = similarities.copy()
        sims[user_index] = -np.inf

        neighbor_count = min(
            self.neighbors,
            self.matrix.shape[0] - 1
        )

        if neighbor_count > 0:

            neighbors = np.argpartition(
                sims, -neighbor_count
            )[-neighbor_count:]

            neighbors = neighbors[
                sims[neighbors] > 0
            ]

            weights = sims[neighbors]

            scores = np.asarray(
                self.positive[neighbors].T
                @ weights
            ).ravel()

        else:

            scores = np.zeros(
                self.matrix.shape[1],
                dtype=np.float32
            )

        seen = set(
            self.matrix[user_index].indices
        )

        scores[list(seen)] = -np.inf

        candidates = np.flatnonzero(
            scores > 0
        )

        order = np.lexsort(
            (candidates, -scores[candidates])
        )

        selected = candidates[
            order[:k]
        ].tolist()

        excluded = seen | set(selected)

        for b in self.fallback:

            if len(selected) >= k:
                break

            if b not in excluded:

                selected.append(int(b))
                excluded.add(int(b))

        return selected

    def recommend_batch(self, batch, k=10):

        similarities = self.similarities(batch)

        return [
            self.recommend_from_similarities(
                int(user_index),
                similarities[j],
                k
            )
            for j, user_index in enumerate(batch)
        ]

    def recommend(self, user_index, k=10):

        return self.recommend_batch(
            [user_index], k
        )[0]
