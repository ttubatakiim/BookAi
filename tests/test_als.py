import unittest
import numpy as np

from scipy.sparse import csr_matrix
from src import explicit_als
from src import implicit_als


class TestALS(unittest.TestCase):

    def setUp(self):

        self.R = csr_matrix(
            np.array([
                [5, 0, 4],
                [0, 3, 5],
                [0, 0, 0]
            ], dtype=np.float32)
        )

        self.C = csr_matrix(
            (self.R.toarray() >= 4).astype(np.float32)
        )

        self.fixed = np.array([
            [1.0, 0.5],
            [0.3, 1.0],
            [0.8, 0.2]
        ], dtype=np.float32)

    def test_explicit_shape(self):

        result = explicit_als.update_factors(
            self.R, self.fixed, 0.1
        )

        self.assertEqual(result.shape, (3, 2))

    def test_implicit_shape(self):

        result = implicit_als.update_factors(
            self.C, self.fixed, 0.1, 1
        )

        self.assertEqual(result.shape, (3, 2))

    def test_explicit_normal_equation(self):

        result = explicit_als.update_factors(
            self.R, self.fixed, 0.1
        )

        V = self.fixed[[0, 2]].astype(np.float64)
        ratings = np.array([5, 4])

        expected = np.linalg.solve(
            V.T @ V + 0.1 * np.eye(2),
            V.T @ ratings
        )

        np.testing.assert_allclose(
            result[0], expected, atol=1e-5
        )

    def test_implicit_normal_equation(self):

        result = implicit_als.update_factors(
            self.C, self.fixed, 0.1, 1
        )

        V = self.fixed.astype(np.float64)

        preference = np.array([1, 0, 1])
        confidence = np.diag([2, 1, 2])

        expected = np.linalg.solve(
            V.T @ confidence @ V + 0.1 * np.eye(2),
            V.T @ confidence @ preference
        )

        np.testing.assert_allclose(
            result[0], expected, atol=1e-5
        )

    def test_explicit_empty_user(self):

        result = explicit_als.update_factors(
            self.R, self.fixed, 0.1
        )

        np.testing.assert_array_equal(
            result[2], np.zeros(2)
        )

    def test_implicit_empty_user(self):

        result = implicit_als.update_factors(
            self.C, self.fixed, 0.1, 1
        )

        np.testing.assert_array_equal(
            result[2], np.zeros(2)
        )

    def test_finite_factors(self):

        a = explicit_als.update_factors(
            self.R, self.fixed, 0.1
        )

        b = implicit_als.update_factors(
            self.C, self.fixed, 0.1, 1
        )

        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.isfinite(b).all())

    def test_explicit_objective_decreases(self):

        row, col = self.R.nonzero()
        ratings = self.R.data

        rng = np.random.default_rng(42)

        P = rng.normal(
            0, 0.1, (3, 2)
        ).astype(np.float32)

        Q = self.fixed.copy()

        _, before = explicit_als.calculate_objective(
            P, Q, row, col, ratings, 0.1
        )

        P = explicit_als.update_factors(
            self.R, Q, 0.1
        )

        Q = explicit_als.update_factors(
            self.R.T.tocsr(), P, 0.1
        )

        _, after = explicit_als.calculate_objective(
            P, Q, row, col, ratings, 0.1
        )

        self.assertLessEqual(after, before + 1e-6)

    def test_implicit_objective_decreases(self):

        pr, pc = self.C.nonzero()

        rng = np.random.default_rng(42)

        X = rng.normal(
            0, 0.01, (3, 2)
        ).astype(np.float32)

        Y = self.fixed.copy()

        before = implicit_als.calculate_objective(
            X, Y, pr, pc, 0.1, 1
        )

        X = implicit_als.update_factors(
            self.C, Y, 0.1, 1
        )

        Y = implicit_als.update_factors(
            self.C.T.tocsr(), X, 0.1, 1
        )

        after = implicit_als.calculate_objective(
            X, Y, pr, pc, 0.1, 1
        )

        self.assertLessEqual(after, before + 1e-6)

    def test_implicit_objective_against_dense(self):

        X = self.fixed.copy()
        Y = self.fixed.copy()

        pr, pc = self.C.nonzero()

        actual = implicit_als.calculate_objective(
            X, Y, pr, pc, 0.1, 1
        )

        X = X.astype(np.float64)
        Y = Y.astype(np.float64)

        P = self.C.toarray()
        confidence = 1 + P

        expected = np.sum(
            confidence * (P - X @ Y.T)**2
        )

        expected += 0.1 * (
            np.sum(X**2) + np.sum(Y**2)
        )

        self.assertAlmostEqual(
            actual, expected, places=6
        )

    def test_invalid_regularization(self):

        with self.assertRaises(ValueError):

            explicit_als.update_factors(
                self.R, self.fixed, 0
            )

        with self.assertRaises(ValueError):

            implicit_als.update_factors(
                self.C, self.fixed, -1, 1
            )

    def test_invalid_alpha(self):

        with self.assertRaises(ValueError):

            implicit_als.update_factors(
                self.C, self.fixed, 0.1, -1
            )

    def test_seed_repeatability(self):

        def fit(seed):

            rng = np.random.default_rng(seed)

            Y = rng.normal(
                0, 0.01, (3, 2)
            ).astype(np.float32)

            for _ in range(3):

                X = implicit_als.update_factors(
                    self.C, Y, 0.1, 1
                )

                Y = implicit_als.update_factors(
                    self.C.T.tocsr(), X, 0.1, 1
                )

            return X, Y

        a, b = fit(42)
        c, d = fit(42)

        np.testing.assert_allclose(a, c)
        np.testing.assert_allclose(b, d)


if __name__ == "__main__":
    unittest.main()
