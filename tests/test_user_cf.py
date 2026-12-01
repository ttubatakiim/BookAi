import unittest
import numpy as np

from scipy.sparse import csr_matrix
from src.user_cf import UserBasedCF


class TestUserBasedCF(unittest.TestCase):

    def setUp(self):

        self.matrix = csr_matrix(
            np.array([
                [5, 4, 0, 0, 0, 0],
                [5, 4, 5, 0, 0, 0],
                [0, 0, 0, 5, 4, 0],
                [4, 5, 4, 3, 0, 0],
                [0, 0, 0, 0, 0, 0]
            ], dtype=np.float32)
        )

        self.model = UserBasedCF(
            self.matrix, neighbors=2
        )

    def test_similarity_shape(self):

        result = self.model.similarities([0, 1])

        self.assertEqual(result.shape, (2, 5))

    def test_cosine_similarity(self):

        result = self.model.similarities([0])

        a = self.matrix[0].toarray().ravel()
        b = self.matrix[1].toarray().ravel()

        expected = np.dot(a, b) / (
            np.linalg.norm(a)
            * np.linalg.norm(b)
        )

        self.assertAlmostEqual(
            float(result[0, 1]),
            float(expected),
            places=6
        )

    def test_positive_neighbor_recommendation(self):

        result = self.model.recommend(0, k=1)

        self.assertEqual(result, [2])

    def test_seen_items_excluded(self):

        result = self.model.recommend(0, k=4)

        self.assertFalse(
            set(result) & {0, 1}
        )

    def test_unique_recommendations(self):

        result = self.model.recommend(0, k=4)

        self.assertEqual(
            len(result), len(set(result))
        )

    def test_batch_consistency(self):

        batch = self.model.recommend_batch(
            [0, 1, 2], k=2
        )

        individual = [
            self.model.recommend(u, k=2)
            for u in [0, 1, 2]
        ]

        self.assertEqual(batch, individual)

    def test_popularity_fallback(self):

        result = self.model.recommend(4, k=3)

        expected = self.model.fallback[:3].tolist()

        self.assertEqual(result, expected)

    def test_single_user_matrix(self):

        matrix = csr_matrix(
            [[5, 0, 0]], dtype=np.float32
        )

        model = UserBasedCF(matrix)

        self.assertEqual(
            model.recommend(0, k=2),
            [1, 2]
        )

    def test_zero_k(self):

        self.assertEqual(
            self.model.recommend(0, k=0),
            []
        )

    def test_insufficient_candidates(self):

        self.assertEqual(
            len(self.model.recommend(0, k=10)),
            4
        )

    def test_invalid_neighbors(self):

        with self.assertRaises(ValueError):

            UserBasedCF(
                self.matrix, neighbors=0
            )

    def test_invalid_k(self):

        with self.assertRaises(ValueError):

            self.model.recommend(0, k=-1)


if __name__ == "__main__":
    unittest.main()
