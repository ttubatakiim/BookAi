import unittest

import numpy as np

from scipy.sparse import csr_matrix

from src.recommendation_service import (
    RecommendationService,
    MODEL_NAMES,
    DEFAULT_MODEL
)


class TestRecommendationService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.matrix = csr_matrix(
            [
                [5, 4, 0, 0, 0, 0, 0, 0],
                [5, 4, 5, 4, 0, 0, 0, 0],
                [0, 0, 5, 4, 5, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0]
            ],
            dtype=np.float32
        )

        cls.users = np.array(
            [101, 102, 103, 104]
        )

        cls.books = np.array(
            [11, 12, 13, 14, 15, 16, 17, 18]
        )

        rng = np.random.default_rng(42)

        cls.P = rng.normal(
            size=(4, 3)
        ).astype(np.float32)

        cls.Q = rng.normal(
            size=(8, 3)
        ).astype(np.float32)

        cls.service = RecommendationService(
            cls.matrix,
            cls.users,
            cls.books,
            cls.P,
            cls.Q,
            threads=1
        )

    def test_available_models(self):

        self.assertEqual(
            len(self.service.available_models()),
            6
        )

    def test_default_model(self):

        result = self.service.recommend(
            101, k=3
        )

        self.assertEqual(
            result["requested_model"],
            DEFAULT_MODEL
        )

    def test_known_user_profile(self):

        profile = self.service.user_profile(101)

        self.assertTrue(profile["known_user"])
        self.assertEqual(
            profile["interaction_count"], 2
        )
        self.assertEqual(
            profile["positive_ratings"], 2
        )
        self.assertAlmostEqual(
            profile["average_rating"], 4.5
        )
        self.assertEqual(
            profile["group"], "1-20"
        )

    def test_unknown_user_profile(self):

        profile = self.service.user_profile(999)

        self.assertFalse(profile["known_user"])
        self.assertEqual(
            profile["interaction_count"], 0
        )
        self.assertEqual(
            profile["group"], "cold-start"
        )
        self.assertIsNone(
            profile["average_rating"]
        )

    def test_empty_user_profile(self):

        profile = self.service.user_profile(104)

        self.assertTrue(profile["known_user"])
        self.assertEqual(
            profile["interaction_count"], 0
        )
        self.assertEqual(
            profile["group"], "cold-start"
        )

    def test_user_history(self):

        history = self.service.user_history(101)

        self.assertEqual(
            history.book_id.tolist(),
            [11, 12]
        )

        self.assertEqual(
            history.rating.tolist(),
            [5, 4]
        )

    def test_unknown_user_history(self):

        history = self.service.user_history(999)

        self.assertTrue(history.empty)

    def test_interaction_count(self):

        self.assertEqual(
            self.service.interaction_count(102),
            4
        )

        self.assertEqual(
            self.service.interaction_count(999),
            0
        )

    def test_adaptive_threshold(self):

        weight = self.service.get_cf_weight

        self.assertEqual(
            weight("adaptive_hybrid", 50), 1
        )

        self.assertEqual(
            weight("adaptive_hybrid", 51), 0
        )

    def test_balanced_threshold(self):

        weight = self.service.get_cf_weight

        self.assertEqual(
            weight("adaptive_weighted_balanced", 50),
            1
        )

        self.assertEqual(
            weight("adaptive_weighted_balanced", 51),
            0.5
        )

    def test_optimized_threshold(self):

        weight = self.service.get_cf_weight

        self.assertEqual(
            weight("adaptive_weighted_optimized", 75),
            0.75
        )

        self.assertEqual(
            weight("adaptive_weighted_optimized", 76),
            0.5
        )

    def test_fixed_weights(self):

        weight = self.service.get_cf_weight

        self.assertEqual(
            weight("cosine_cf", 100), 1
        )

        self.assertEqual(
            weight("implicit_als", 100), 0
        )

        self.assertEqual(
            weight("weighted_hybrid", 100),
            0.75
        )

    def test_zero_interaction_weights(self):

        for model in MODEL_NAMES:

            with self.subTest(model=model):

                self.assertIsNone(
                    self.service.get_cf_weight(
                        model, 0
                    )
                )

    def test_unknown_user_fallback(self):

        for model in MODEL_NAMES:

            with self.subTest(model=model):

                result = self.service.recommend(
                    999, model, k=3
                )

                self.assertEqual(
                    result["effective_model"],
                    "popularity"
                )

                self.assertIsNone(
                    result["cf_weight"]
                )

                self.assertEqual(
                    len(result["book_ids"]), 3
                )

    def test_empty_user_fallback(self):

        result = self.service.recommend(
            104, k=3
        )

        self.assertEqual(
            result["effective_model"],
            "popularity"
        )

    def test_seen_exclusion(self):

        for model in MODEL_NAMES:

            result = self.service.recommend(
                101, model, k=3
            )

            self.assertFalse(
                {11, 12} & set(
                    result["book_ids"]
                )
            )

    def test_unique_recommendations(self):

        for model in MODEL_NAMES:

            books = self.service.recommend(
                101, model, k=5
            )["book_ids"]

            self.assertEqual(
                len(books), len(set(books))
            )

    def test_valid_book_identifiers(self):

        valid = set(self.books)

        for model in MODEL_NAMES:

            books = self.service.recommend(
                101, model, k=3
            )["book_ids"]

            self.assertTrue(
                set(books) <= valid
            )

    def test_recommendation_count(self):

        for model in MODEL_NAMES:

            books = self.service.recommend(
                101, model, k=3
            )["book_ids"]

            self.assertEqual(len(books), 3)

    def test_zero_k(self):

        result = self.service.recommend(
            101, k=0
        )

        self.assertEqual(
            result["book_ids"], []
        )

    def test_negative_k(self):

        with self.assertRaises(ValueError):

            self.service.recommend(
                101, k=-1
            )

    def test_invalid_model(self):

        with self.assertRaises(ValueError):

            self.service.recommend(
                101,
                model="unknown"
            )

    def test_negative_interaction_count(self):

        with self.assertRaises(ValueError):

            self.service.get_cf_weight(
                "cosine_cf", -1
            )

    def test_compare_models(self):

        results = self.service.compare_models(
            101, k=3
        )

        self.assertEqual(
            len(results), 6
        )

        self.assertEqual(
            {
                r["requested_model"]
                for r in results
            },
            set(MODEL_NAMES)
        )

    def test_deterministic_recommendations(self):

        for model in MODEL_NAMES:

            first = self.service.recommend(
                101, model, k=3
            )

            second = self.service.recommend(
                101, model, k=3
            )

            self.assertEqual(
                first["book_ids"],
                second["book_ids"]
            )

    def test_factor_shape_validation(self):

        with self.assertRaises(ValueError):

            RecommendationService(
                self.matrix,
                self.users,
                self.books,
                self.P[:2],
                self.Q
            )

    def test_nonfinite_factor_validation(self):

        invalid = self.P.copy()

        invalid[0, 0] = np.nan

        with self.assertRaises(ValueError):

            RecommendationService(
                self.matrix,
                self.users,
                self.books,
                invalid,
                self.Q
            )


if __name__ == "__main__":
    unittest.main()
