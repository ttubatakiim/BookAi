import tempfile
import unittest

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix

from fastapi.testclient import TestClient

from api.main import app

from api.session_service import SessionService

from api.dependencies.auth import get_session_service
from api.dependencies.catalog import get_catalog

from api.dependencies.recommendations import (
    get_personalized_engine
)

from src.database import Database
from src.auth_service import AuthService
from src.book_metadata import BookMetadataService
from src.catalog_service import CatalogService

from src.recommendation_service import RecommendationService

from src.personalized_recommendation import (
    PersonalizedRecommendationService
)


def build_engine():

    matrix = csr_matrix(
        np.array([
            [5, 0, 4, 0, 0, 1],
            [4, 5, 0, 0, 1, 0],
            [0, 1, 0, 5, 4, 0],
            [0, 0, 0, 5, 5, 4]
        ], dtype=np.float32)
    )

    users = np.array([1, 2, 3, 4])
    books = np.array([10, 20, 30, 40, 50, 60])

    P = np.zeros((4, 2), dtype=np.float32)

    Q = np.array([
        [1.0, 0.0],
        [0.9, 0.1],
        [0.8, 0.2],
        [0.0, 1.0],
        [0.1, 0.9],
        [0.2, 0.8]
    ], dtype=np.float32)

    research = RecommendationService(
        matrix,
        users,
        books,
        P,
        Q,
        threads=1
    )

    return PersonalizedRecommendationService(
        research
    )


class TestPersonalizedRecommendation(unittest.TestCase):

    def setUp(self):
        self.service = build_engine()

    def test_cold_start(self):

        result = self.service.recommend({}, k=3)

        self.assertEqual(
            result["effective_model"], "popularity"
        )

        self.assertEqual(
            result["interaction_count"], 0
        )

        self.assertEqual(
            len(result["book_ids"]), 3
        )

    def test_no_positive_ratings(self):

        result = self.service.recommend(
            {10: 1, 20: 2},
            k=3
        )

        self.assertEqual(
            result["fallback_reason"],
            "no_positive_ratings"
        )

        self.assertEqual(
            result["effective_model"], "popularity"
        )

    def test_fold_in_normal_equation(self):

        indices = np.array([0, 2])

        actual = self.service.fold_in(indices)

        Q = self.service.Q.astype(np.float64)

        V = Q[indices]

        A = (
            Q.T @ Q
            + self.service.alpha * (V.T @ V)
            + self.service.reg * np.eye(Q.shape[1])
        )

        rhs = (
            1 + self.service.alpha
        ) * V.sum(axis=0)

        expected = np.linalg.solve(A, rhs)

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-6
        )

    def test_empty_fold_in(self):

        result = self.service.fold_in([])

        np.testing.assert_array_equal(
            result, np.zeros(2)
        )

    def test_unknown_book_rating(self):

        result = self.service.recommend(
            {999: 5}, k=3
        )

        self.assertEqual(
            result["ignored_ratings"], 1
        )

        self.assertEqual(
            result["effective_model"], "popularity"
        )

    def test_cf_route(self):

        result = self.service.recommend(
            {10: 5},
            model="cosine_cf",
            k=3
        )

        self.assertEqual(result["cf_weight"], 1.0)
        self.assertEqual(result["als_weight"], 0.0)

    def test_als_route(self):

        result = self.service.recommend(
            {10: 5},
            model="implicit_als",
            k=3
        )

        self.assertEqual(result["cf_weight"], 0.0)
        self.assertEqual(result["als_weight"], 1.0)

    def test_optimized_hybrid_weights(self):

        result = self.service.recommend(
            {10: 5},
            model="adaptive_weighted_optimized",
            k=3
        )

        self.assertEqual(result["cf_weight"], 0.75)
        self.assertEqual(result["als_weight"], 0.25)

    def test_balanced_hybrid_weights(self):

        result = self.service.recommend(
            {10: 5},
            model="adaptive_weighted_balanced",
            k=3
        )

        self.assertEqual(result["cf_weight"], 1.0)
        self.assertEqual(result["als_weight"], 0.0)

    def test_seen_and_completed_exclusion(self):

        for model in self.service.research.available_models():

            with self.subTest(model=model):

                result = self.service.recommend(
                    {10: 5, 20: 2},
                    completed_book_ids=[30],
                    model=model,
                    k=3
                )

                ids = result["book_ids"]

                self.assertEqual(len(ids), 3)
                self.assertEqual(len(set(ids)), 3)

                self.assertFalse(
                    set(ids) & {10, 20, 30}
                )

    def test_all_books_excluded(self):

        ratings = {
            int(book): 5
            for book in self.service.books
        }

        result = self.service.recommend(
            ratings, k=10
        )

        self.assertEqual(result["book_ids"], [])

    def test_zero_k(self):

        result = self.service.recommend(
            {10: 5}, k=0
        )

        self.assertEqual(result["book_ids"], [])

    def test_deterministic_ranking(self):

        first = self.service.recommend(
            {10: 5, 20: 4}, k=3
        )

        second = self.service.recommend(
            {20: 4, 10: 5}, k=3
        )

        self.assertEqual(
            first["book_ids"],
            second["book_ids"]
        )

    def test_research_factors_not_modified(self):

        before = self.service.Q.copy()

        self.service.recommend(
            {10: 5},
            model="implicit_als",
            k=3
        )

        np.testing.assert_array_equal(
            before, self.service.Q
        )

    def test_invalid_rating(self):

        for rating in [0, 6, True, 4.5]:

            with self.subTest(rating=rating):

                with self.assertRaises(ValueError):

                    self.service.recommend(
                        {10: rating}
                    )


class TestPersonalizedAPI(unittest.TestCase):

    PASSWORD = "BookAI-Test-Password-123"

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.db = Database(
            Path(self.temp.name) / "test.db"
        )

        self.auth = AuthService(self.db)
        self.sessions = SessionService(self.auth)

        self.user = self.auth.register(
            "reader1",
            "Test Reader",
            self.PASSWORD
        )

        self.token = self.sessions.issue(
            self.user["id"]
        )

        self.headers = {
            "Authorization": f"Bearer {self.token}"
        }

        self.engine = build_engine()

        data = pd.DataFrame({
            "book_id": [10, 20, 30, 40, 50, 60],
            "goodreads_book_id": [
                101, 102, 103, 104, 105, 106
            ],
            "title": [
                f"Book {i}" for i in range(6)
            ],
            "authors": ["Author"] * 6,
            "average_rating": [4.0] * 6,
            "ratings_count": [100] * 6,
            "original_publication_year": [2000] * 6,
            "language_code": ["eng"] * 6,
            "image_url": [None] * 6,
            "small_image_url": [None] * 6
        })

        self.catalog = CatalogService(
            BookMetadataService(data)
        )

        dependencies = {
            get_session_service: lambda: self.sessions,
            get_catalog: lambda: self.catalog,
            get_personalized_engine: lambda: self.engine
        }

        for dependency, override in dependencies.items():

            app.dependency_overrides[dependency] = override

            self.addCleanup(
                app.dependency_overrides.pop,
                dependency,
                None
            )

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def recommend(self, headers=None):

        response = self.client.get(
            "/api/v1/recommendations?limit=3",
            headers=headers or self.headers
        )

        self.assertEqual(response.status_code, 200)

        return response.json()

    def test_unauthorized(self):

        response = self.client.get(
            "/api/v1/recommendations"
        )

        self.assertEqual(response.status_code, 401)

    def test_research_user_id_isolation(self):

        self.assertIn(
            self.user["id"],
            self.engine.research.user_index
        )

        result = self.recommend()

        self.assertEqual(
            result["interaction_count"], 0
        )

        self.assertEqual(
            result["effective_model"], "popularity"
        )

    def test_live_rating_updates_profile(self):

        before = self.recommend()

        response = self.client.put(
            "/api/v1/ratings/10",
            headers=self.headers,
            json={"rating": 5}
        )

        self.assertEqual(response.status_code, 200)

        after = self.recommend()

        self.assertEqual(
            before["interaction_count"], 0
        )

        self.assertEqual(
            after["interaction_count"], 1
        )

        self.assertNotIn(10, after["book_ids"])

        self.assertNotEqual(
            after["effective_model"], "popularity"
        )

    def test_completed_book_exclusion(self):

        response = self.client.put(
            "/api/v1/library/50/status",
            headers=self.headers,
            json={"status": "completed"}
        )

        self.assertEqual(response.status_code, 200)

        self.assertNotIn(
            50, self.recommend()["book_ids"]
        )

    def test_default_model_setting(self):

        with self.db.connect() as conn:

            conn.execute("""
                UPDATE settings
                SET value = ?
                WHERE key = 'default_model'
            """, ("adaptive_weighted_optimized",))

        self.client.put(
            "/api/v1/ratings/10",
            headers=self.headers,
            json={"rating": 5}
        )

        result = self.recommend()

        self.assertEqual(
            result["requested_model"],
            "adaptive_weighted_optimized"
        )

        self.assertEqual(
            result["cf_weight"], 0.75
        )

    def test_invalid_model_setting_fallback(self):

        with self.db.connect() as conn:

            conn.execute("""
                UPDATE settings
                SET value = 'unknown_model'
                WHERE key = 'default_model'
            """)

        result = self.recommend()

        self.assertEqual(
            result["requested_model"],
            "adaptive_weighted_balanced"
        )

    def test_rank_and_metadata(self):

        result = self.recommend()

        self.assertEqual(
            [b["rank"] for b in result["books"]],
            [1, 2, 3]
        )

        self.assertEqual(
            [b["book_id"] for b in result["books"]],
            result["book_ids"]
        )

    def test_application_user_isolation(self):

        self.client.put(
            "/api/v1/ratings/10",
            headers=self.headers,
            json={"rating": 5}
        )

        other = self.auth.register(
            "reader2",
            "Second Reader",
            self.PASSWORD
        )

        token = self.sessions.issue(other["id"])

        result = self.recommend(
            {"Authorization": f"Bearer {token}"}
        )

        self.assertEqual(
            result["interaction_count"], 0
        )

    def test_invalid_limit(self):

        for limit in [0, 51]:

            response = self.client.get(
                f"/api/v1/recommendations?limit={limit}",
                headers=self.headers
            )

            self.assertEqual(
                response.status_code, 422
            )


if __name__ == "__main__":
    unittest.main()