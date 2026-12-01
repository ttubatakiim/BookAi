def select_model(interaction_count, threshold=50):

    if interaction_count < 0:
        raise ValueError(
            "Interaction count cannot be negative."
        )

    if threshold < 1:
        raise ValueError(
            "Threshold must be at least 1."
        )

    if interaction_count == 0:
        return "popularity"

    if interaction_count <= threshold:
        return "cosine_cf"

    return "implicit_als"


import numpy as np

from src.user_cf import UserBasedCF
from src.ranking import top_k_indices


class AdaptiveHybrid:

    def __init__(
        self,
        matrix,
        user_factors,
        item_factors,
        threshold=50,
        neighbors=30
    ):

        if threshold < 1:
            raise ValueError("Invalid threshold.")

        self.matrix = matrix.tocsr()

        self.P = user_factors
        self.Q = item_factors
        self.threshold = threshold

        if self.P.shape[0] != matrix.shape[0]:
            raise ValueError("User alignment error.")

        if self.Q.shape[0] != matrix.shape[1]:
            raise ValueError("Item alignment error.")

        if self.P.shape[1] != self.Q.shape[1]:
            raise ValueError("Factor dimension mismatch.")

        if not np.isfinite(self.P).all():
            raise ValueError("Invalid user factors.")

        if not np.isfinite(self.Q).all():
            raise ValueError("Invalid item factors.")

        self.cf = UserBasedCF(
            self.matrix, neighbors
        )

        self.popularity = np.argsort(
            -np.asarray(
                self.matrix.getnnz(axis=0)
            ),
            kind="stable"
        )

        self.counts = np.diff(
            self.matrix.indptr
        )

    def route(self, user_index):

        return select_model(
            int(self.counts[user_index]),
            self.threshold
        )

    def recommend_batch(self, batch, k=10):

        if k < 0:
            raise ValueError("Invalid k.")

        results = [None] * len(batch)

        cf_positions = []
        als_positions = []

        for j, u in enumerate(batch):

            model = self.route(u)

            if model == "cosine_cf":

                cf_positions.append(j)

            elif model == "implicit_als":

                als_positions.append(j)

            else:

                results[j] = (
                    self.popularity[:k].tolist()
                )

        if cf_positions:

            cf_users = [
                batch[j]
                for j in cf_positions
            ]

            recommendations = (
                self.cf.recommend_batch(
                    cf_users, k
                )
            )

            for j, selected in zip(
                cf_positions, recommendations
            ):

                results[j] = selected

        if als_positions:

            als_users = [
                batch[j]
                for j in als_positions
            ]

            scores = (
                self.P[als_users] @ self.Q.T
            )

            for i, j in enumerate(als_positions):

                u = batch[j]

                seen = self.matrix[u].indices

                results[j] = top_k_indices(
                    scores[i], seen, k
                ).tolist()

        return results

    def recommend(self, user_index, k=10):

        return self.recommend_batch(
            [user_index], k
        )[0]
