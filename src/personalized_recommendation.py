from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from src.implicit_als import update_factors
from src.hybrid import weighted_rrf
from src.ranking import top_k_indices

from src.recommendation_service import (
    MODEL_NAMES,
    DEFAULT_MODEL
)


class PersonalizedRecommendationService:

    def __init__(self, research_service):
        self.research = research_service
        self.cf = research_service.cf
        self.books = research_service.books
        self.Q = research_service.Q
        self.book_index = research_service.book_index
        self.popularity = research_service.popularity
        self.reg = 0.1
        self.alpha = 1.0

    def prepare_profile(self, ratings):

        indices = []
        values = []

        for book_id, rating in ratings.items():

            if isinstance(rating, (bool, np.bool_)):
                raise ValueError("Invalid rating")

            if rating not in (1, 2, 3, 4, 5):
                raise ValueError("Invalid rating")

            index = self.book_index.get(int(book_id))

            if index is not None:
                indices.append(index)
                values.append(float(rating))

        order = np.argsort(indices)

        return (
            np.asarray(indices, dtype=np.int64)[order],
            np.asarray(values, dtype=np.float32)[order]
        )

    def fill_popularity(self, selected, excluded, k):

        selected = list(dict.fromkeys(
            int(item) for item in selected
            if int(item) not in excluded
        ))[:k]

        used = set(excluded) | set(selected)

        for item in self.popularity:

            if len(selected) >= k:
                break

            item = int(item)

            if item not in used:
                selected.append(item)
                used.add(item)

        return selected

    def cf_candidates(
        self, indices, values, excluded, k
    ):

        if len(indices) == 0 or k == 0:
            return []

        norm = np.linalg.norm(values)

        if norm <= 0:
            return []

        profile = csr_matrix(
            (
                values / norm,
                (
                    np.zeros(len(indices), dtype=np.int64),
                    indices
                )
            ),
            shape=(1, len(self.books))
        )

        similarities = (
            profile @ self.cf.normalized_t
        ).toarray().ravel()

        valid = np.flatnonzero(similarities > 0)

        if len(valid) == 0:
            return []

        order = np.lexsort(
            (valid, -similarities[valid])
        )

        neighbors = valid[
            order[:self.cf.neighbors]
        ]

        weights = similarities[neighbors]

        scores = np.asarray(
            self.cf.positive[neighbors].T @ weights
        ).ravel()

        if excluded:
            scores[list(excluded)] = -np.inf

        candidates = np.flatnonzero(scores > 0)

        if len(candidates) == 0:
            return []

        order = np.lexsort(
            (candidates, -scores[candidates])
        )

        selected = candidates[order[:k]].tolist()

        return self.fill_popularity(
            selected, excluded, k
        )

    def fold_in(self, positive_indices):

        positive_indices = np.unique(
            np.asarray(
                positive_indices, dtype=np.int64
            )
        )

        profile = csr_matrix(
            (
                np.ones(
                    len(positive_indices),
                    dtype=np.float32
                ),
                (
                    np.zeros(
                        len(positive_indices),
                        dtype=np.int64
                    ),
                    positive_indices
                )
            ),
            shape=(1, len(self.books))
        )

        factors = update_factors(
            profile,
            self.Q,
            self.reg,
            self.alpha
        )

        return factors[0]

    def als_candidates(
        self, positive_indices, excluded, k
    ):

        if len(positive_indices) == 0 or k == 0:
            return []

        factors = self.fold_in(positive_indices)

        scores = factors @ self.Q.T

        seen = np.asarray(
            sorted(excluded), dtype=np.int64
        )

        return top_k_indices(
            scores, seen, k
        ).tolist()

    def recommend(
        self,
        ratings,
        completed_book_ids=(),
        model=DEFAULT_MODEL,
        k=10
    ):

        start = perf_counter()

        if model not in MODEL_NAMES:
            raise ValueError("Unknown model")

        if k < 0:
            raise ValueError(
                "Invalid recommendation count"
            )

        indices, values = self.prepare_profile(
            ratings
        )

        positive_indices = indices[values >= 4]

        excluded = set(indices.tolist())

        for book_id in completed_book_ids:

            index = self.book_index.get(int(book_id))

            if index is not None:
                excluded.add(index)

        count = len(indices)

        weight = self.research.get_cf_weight(
            model, count
        )

        candidates = max(100, k)

        selected = []
        cf_items = []
        als_items = []

        fallback_reason = None

        if count == 0:

            weight = None
            fallback_reason = "no_supported_ratings"

        elif len(positive_indices) == 0:

            weight = None
            fallback_reason = "no_positive_ratings"

        if weight is not None and k > 0:

            if weight > 0:

                cf_items = self.cf_candidates(
                    indices,
                    values,
                    excluded,
                    candidates
                )

            if weight < 1:

                als_items = self.als_candidates(
                    positive_indices,
                    excluded,
                    candidates
                )

            if weight == 1 and not cf_items:

                weight = None
                fallback_reason = "no_cf_candidates"

            elif weight == 0 and not als_items:

                weight = None
                fallback_reason = "no_als_candidates"

            elif 0 < weight < 1:

                if not cf_items and not als_items:

                    weight = None
                    fallback_reason = "no_model_candidates"

                elif not cf_items:

                    weight = 0.0

                elif not als_items:

                    weight = 1.0

        if weight is None:

            effective_model = "popularity"

        elif weight == 1:

            selected = cf_items[:k]
            effective_model = "cosine_cf"

        elif weight == 0:

            selected = als_items[:k]
            effective_model = "implicit_als"

        else:

            selected = weighted_rrf(
                cf_items,
                als_items,
                weight=weight,
                rank_constant=60,
                k=k
            )

            effective_model = model

        selected = self.fill_popularity(
            selected, excluded, k
        )

        return {
            "requested_model": model,
            "effective_model": effective_model,
            "interaction_count": count,
            "positive_ratings": len(positive_indices),
            "ignored_ratings": len(ratings) - count,
            "cf_weight": weight,
            "als_weight": (
                None if weight is None
                else 1.0 - weight
            ),
            "fallback_reason": fallback_reason,
            "latency_ms": (perf_counter() - start) * 1000,
            "book_ids": [
                int(self.books[item])
                for item in selected
            ]
        }