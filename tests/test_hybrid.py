import unittest
import numpy as np

from scipy.sparse import csr_matrix

from src.hybrid import (
    select_model,
    select_weight,
    weighted_rrf,
    AdaptiveHybrid
)

from src.ranking import top_k_indices


class TestHybridRouting(unittest.TestCase):

    def test_cold_start(self):

        self.assertEqual(
            select_model(0), "popularity"
        )

    def test_low_activity(self):

        self.assertEqual(
            select_model(1), "cosine_cf"
        )

    def test_threshold_boundary(self):

        self.assertEqual(
            select_model(50), "cosine_cf"
        )

        self.assertEqual(
            select_model(51), "implicit_als"
        )

    def test_custom_threshold(self):

        self.assertEqual(
            select_model(75, 75), "cosine_cf"
        )

        self.assertEqual(
            select_model(76, 75), "implicit_als"
        )

    def test_invalid_count(self):

        with self.assertRaises(ValueError):
            select_model(-1)

    def test_invalid_threshold(self):

        with self.assertRaises(ValueError):
            select_model(10, 0)


class TestAdaptiveWeights(unittest.TestCase):

    def test_cold_start_weight(self):

        self.assertIsNone(select_weight(0))

    def test_balanced_configuration(self):

        self.assertEqual(
            select_weight(50, 50, 1, 0.5),
            1
        )

        self.assertEqual(
            select_weight(51, 50, 1, 0.5),
            0.5
        )

    def test_optimized_configuration(self):

        self.assertEqual(
            select_weight(75, 75, 0.75, 0.5),
            0.75
        )

        self.assertEqual(
            select_weight(76, 75, 0.75, 0.5),
            0.5
        )

    def test_invalid_count(self):

        with self.assertRaises(ValueError):
            select_weight(-1)

    def test_invalid_threshold(self):

        with self.assertRaises(ValueError):
            select_weight(10, threshold=0)

    def test_invalid_weights(self):

        with self.assertRaises(ValueError):

            select_weight(
                10, low_weight=1.5
            )

        with self.assertRaises(ValueError):

            select_weight(
                10, high_weight=-0.1
            )


class TestWeightedRRF(unittest.TestCase):

    def setUp(self):

        self.cf = [1, 2, 3, 4, 5]
        self.als = [3, 2, 6, 1, 7]

    def test_cf_endpoint(self):

        self.assertEqual(
            weighted_rrf(
                self.cf,
                self.als,
                weight=1,
                k=5
            ),
            self.cf
        )

    def test_als_endpoint(self):

        self.assertEqual(
            weighted_rrf(
                self.cf,
                self.als,
                weight=0,
                k=5
            ),
            self.als
        )

    def test_equal_weight(self):

        self.assertEqual(
            weighted_rrf(
                self.cf,
                self.als,
                weight=0.5,
                k=5
            ),
            [3, 2, 1, 6, 4]
        )

    def test_candidate_union(self):

        result = weighted_rrf(
            self.cf, self.als, k=10
        )

        self.assertEqual(
            set(result),
            set(self.cf) | set(self.als)
        )

    def test_duplicates_removed(self):

        result = weighted_rrf(
            [1, 1, 2],
            [2, 2, 3],
            k=10
        )

        self.assertEqual(
            len(result), len(set(result))
        )

    def test_deterministic_tie(self):

        result = weighted_rrf(
            [2], [1],
            weight=0.5, k=2
        )

        self.assertEqual(result, [1, 2])

    def test_empty_candidates(self):

        self.assertEqual(
            weighted_rrf([], []),
            []
        )

    def test_zero_k(self):

        self.assertEqual(
            weighted_rrf(
                self.cf, self.als, k=0
            ),
            []
        )

    def test_invalid_weight(self):

        with self.assertRaises(ValueError):

            weighted_rrf(
                self.cf, self.als, weight=1.1
            )

    def test_invalid_rank_constant(self):

        with self.assertRaises(ValueError):

            weighted_rrf(
                self.cf, self.als,
                rank_constant=0
            )

    def test_invalid_k(self):

        with self.assertRaises(ValueError):

            weighted_rrf(
                self.cf, self.als, k=-1
            )


class TestAdaptiveHybrid(unittest.TestCase):

    def setUp(self):

        self.matrix = csr_matrix(
            np.array([
                [0, 0, 0, 0, 0, 0],
                [5, 0, 0, 0, 0, 0],
                [5, 4, 5, 0, 0, 0],
                [4, 5, 0, 5, 0, 0]
            ], dtype=np.float32)
        )

        rng = np.random.default_rng(42)

        self.P = rng.normal(
            size=(4, 3)
        ).astype(np.float32)

        self.Q = rng.normal(
            size=(6, 3)
        ).astype(np.float32)

        self.model = AdaptiveHybrid(
            self.matrix,
            self.P,
            self.Q,
            threshold=2,
            neighbors=2
        )

    def test_cold_start_route(self):

        self.assertEqual(
            self.model.route(0), "popularity"
        )

        self.assertEqual(
            self.model.recommend(0, 3),
            self.model.popularity[:3].tolist()
        )

    def test_cf_route(self):

        self.assertEqual(
            self.model.route(1), "cosine_cf"
        )

        self.assertEqual(
            self.model.recommend(1, 3),
            self.model.cf.recommend(1, 3)
        )

    def test_als_route(self):

        self.assertEqual(
            self.model.route(2), "implicit_als"
        )

        expected = top_k_indices(
            self.P[2] @ self.Q.T,
            self.matrix[2].indices,
            3
        ).tolist()

        self.assertEqual(
            self.model.recommend(2, 3),
            expected
        )

    def test_mixed_batch(self):

        batch = [0, 1, 2, 3]

        result = self.model.recommend_batch(
            batch, k=3
        )

        expected = [
            self.model.recommend(u, k=3)
            for u in batch
        ]

        self.assertEqual(result, expected)

    def test_seen_items_excluded(self):

        for u in range(4):

            result = self.model.recommend(u, 3)

            seen = set(
                self.matrix[u].indices
            )

            self.assertFalse(
                seen & set(result)
            )

    def test_unique_items(self):

        for u in range(4):

            result = self.model.recommend(u, 3)

            self.assertEqual(
                len(result), len(set(result))
            )

    def test_user_factor_mismatch(self):

        with self.assertRaises(ValueError):

            AdaptiveHybrid(
                self.matrix,
                self.P[:2],
                self.Q
            )

    def test_item_factor_mismatch(self):

        with self.assertRaises(ValueError):

            AdaptiveHybrid(
                self.matrix,
                self.P,
                self.Q[:2]
            )

    def test_latent_dimension_mismatch(self):

        with self.assertRaises(ValueError):

            AdaptiveHybrid(
                self.matrix,
                self.P,
                self.Q[:, :2]
            )

    def test_nonfinite_factors(self):

        bad = self.P.copy()
        bad[0, 0] = np.nan

        with self.assertRaises(ValueError):

            AdaptiveHybrid(
                self.matrix,
                bad,
                self.Q
            )


if __name__ == "__main__":
    unittest.main()
