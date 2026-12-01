import unittest
import numpy as np

from src.ranking import top_k_indices


class TestRanking(unittest.TestCase):

    def test_descending_order(self):

        scores = [0.1, 0.9, 0.5, 0.3]

        result = top_k_indices(scores, [], 3)

        self.assertEqual(
            result.tolist(), [1, 2, 3]
        )

    def test_seen_excluded(self):

        scores = [0.1, 0.9, 0.5, 0.3]

        result = top_k_indices(scores, [1], 2)

        self.assertEqual(
            result.tolist(), [2, 3]
        )

    def test_tie_breaking(self):

        result = top_k_indices(
            [0.5, 0.5, 0.5], [], 2
        )

        self.assertEqual(
            result.tolist(), [0, 1]
        )

    def test_non_finite_scores(self):

        result = top_k_indices(
            [np.nan, np.inf, 0.5, -np.inf],
            [], 10
        )

        self.assertEqual(result.tolist(), [2])

    def test_all_items_seen(self):

        result = top_k_indices(
            [0.1, 0.2], [0, 1], 10
        )

        self.assertEqual(len(result), 0)

    def test_fewer_candidates_than_k(self):

        result = top_k_indices(
            [0.1, 0.9], [], 10
        )

        self.assertEqual(
            result.tolist(), [1, 0]
        )

    def test_input_not_mutated(self):

        scores = np.array(
            [0.1, 0.9], dtype=np.float32
        )

        original = scores.copy()

        top_k_indices(scores, [1], 1)

        np.testing.assert_array_equal(
            scores, original
        )

    def test_zero_k(self):

        result = top_k_indices(
            [0.1, 0.2], [], 0
        )

        self.assertEqual(len(result), 0)


if __name__ == "__main__":
    unittest.main()
