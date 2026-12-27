import unittest
import tempfile

from pathlib import Path

import numpy as np

from scipy.sparse import csr_matrix

from fastapi.testclient import TestClient

from api.main import app

from api.dependencies.auth import (
    get_session_service
)

from api.dependencies.catalog import get_catalog

from api.dependencies.recommendations import (
    get_research_engine
)

from api.session_service import SessionService

from src.database import Database
from src.auth_service import AuthService

from src.recommendation_service import (
    RecommendationService,
    MODEL_NAMES
)


BASE = "/api/v1/admin/research"

PASSWORD = "ResearchTest123!"


class FakeCatalog:

    def get_book(self, book_id):

        return {
            "book_id": int(book_id),
            "title": f"Test Book {book_id}",
            "authors": "Test Author",
            "average_rating": 4.0
        }


class TestResearchAPI(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp.cleanup)

        self.db = Database(
            Path(self.temp.name) / "research.db"
        )

        self.auth = AuthService(self.db)

        self.sessions = SessionService(
            self.auth
        )

        self.auth.bootstrap_admin(
            "labadmin",
            "Lab Administrator",
            PASSWORD
        )

        self.auth.register(
            "labreader",
            "Lab Reader",
            PASSWORD
        )

        matrix = csr_matrix(
            [
                [5, 4, 0, 0, 0, 0, 0, 0],
                [5, 0, 4, 5, 0, 0, 0, 0],
                [0, 4, 0, 5, 5, 0, 0, 0]
            ],
            dtype=np.float32
        )

        rng = np.random.default_rng(42)

        self.engine = RecommendationService(
            matrix=matrix,
            users=np.array([1001, 1002, 1003]),
            books=np.arange(1, 9),
            user_factors=rng.random(
                (3, 2)
            ).astype(np.float32),
            item_factors=rng.random(
                (8, 2)
            ).astype(np.float32),
            threads=1
        )

        previous = app.dependency_overrides.copy()

        self.addCleanup(
            self.restore_overrides,
            previous
        )

        app.dependency_overrides[
            get_session_service
        ] = lambda: self.sessions

        app.dependency_overrides[
            get_catalog
        ] = lambda: FakeCatalog()

        app.dependency_overrides[
            get_research_engine
        ] = lambda: self.engine

        self.client = TestClient(app)

        self.addCleanup(self.client.close)

        self.admin_headers = self.login("labadmin")
        self.reader_headers = self.login("labreader")

    def restore_overrides(self, previous):

        app.dependency_overrides.clear()

        app.dependency_overrides.update(previous)

    def login(self, username):

        response = self.client.post(
            "/api/v1/auth/login",
            json={
                "username": username,
                "password": PASSWORD
            }
        )

        self.assertEqual(
            response.status_code,
            200,
            response.text
        )

        return {
            "Authorization":
                f"Bearer {response.json()['access_token']}"
        }

    def admin_get(self, path):

        return self.client.get(
            BASE + path,
            headers=self.admin_headers
        )

    def test_unauthenticated(self):

        for path in (
            "/summary",
            "/users/1001",
            "/users/1001/compare"
        ):

            response = self.client.get(
                BASE + path
            )

            self.assertEqual(
                response.status_code,
                401
            )

    def test_reader_denied(self):

        for path in (
            "/summary",
            "/users/1001",
            "/users/1001/compare"
        ):

            response = self.client.get(
                BASE + path,
                headers=self.reader_headers
            )

            self.assertEqual(
                response.status_code,
                403
            )

    def test_research_summary(self):

        response = self.admin_get("/summary")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["research_users"], 3)
        self.assertEqual(data["books"], 8)
        self.assertEqual(data["training_interactions"], 8)
        self.assertEqual(data["model_count"], 6)
        self.assertEqual(data["latent_factors"], 2)
        self.assertEqual(data["groups"]["1-20"], 3)

    def test_research_profile(self):

        response = self.admin_get("/users/1001")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        profile = data["profile"]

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
            data["history"]["total"], 2
        )

    def test_history_pagination(self):

        response = self.admin_get(
            "/users/1001?page=1&page_size=1"
        )

        self.assertEqual(response.status_code, 200)

        history = response.json()["history"]

        self.assertEqual(len(history["items"]), 1)

        self.assertEqual(history["total"], 2)

        self.assertEqual(history["total_pages"], 2)

    def test_unknown_research_user(self):

        response = self.admin_get(
            "/users/9999"
        )

        self.assertEqual(response.status_code, 404)

    def test_unknown_comparison_user(self):

        response = self.admin_get(
            "/users/9999/compare"
        )

        self.assertEqual(response.status_code, 404)

    def test_all_six_models(self):

        response = self.admin_get(
            "/users/1001/compare?limit=3"
        )

        self.assertEqual(
            response.status_code,
            200,
            response.text
        )

        models = response.json()["models"]

        self.assertEqual(len(models), 6)

        self.assertEqual(
            {
                model["requested_model"]
                for model in models
            },
            set(MODEL_NAMES)
        )

    def test_recommendation_integrity(self):

        response = self.admin_get(
            "/users/1001/compare?limit=3"
        )

        self.assertEqual(response.status_code, 200)

        for model in response.json()["models"]:

            ids = model["book_ids"]

            self.assertEqual(len(ids), 3)

            self.assertEqual(
                len(set(ids)), len(ids)
            )

            self.assertTrue(
                set(ids).isdisjoint({1, 2})
            )

            self.assertEqual(
                [
                    book["book_id"]
                    for book in model["books"]
                ],
                ids
            )

            self.assertEqual(
                [
                    book["rank"]
                    for book in model["books"]
                ],
                [1, 2, 3]
            )

            self.assertGreaterEqual(
                model["latency_ms"], 0
            )

    def test_overlap_analysis(self):

        response = self.admin_get(
            "/users/1001/compare?limit=3"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(len(data["overlap"]), 15)

        for item in data["overlap"]:

            self.assertGreaterEqual(
                item["jaccard_similarity"], 0
            )

            self.assertLessEqual(
                item["jaccard_similarity"], 1
            )

            self.assertLessEqual(
                item["common_books"], 3
            )

    def test_invalid_limit(self):

        response = self.admin_get(
            "/users/1001/compare?limit=51"
        )

        self.assertEqual(response.status_code, 422)

    def test_application_research_id_isolation(self):

        response = self.admin_get("/users/1")

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()