import tempfile
import unittest

from pathlib import Path

import pandas as pd

from fastapi.testclient import TestClient

from api.main import app
from api.session_service import SessionService
from api.dependencies.auth import get_session_service
from api.dependencies.catalog import get_catalog

from src.database import Database
from src.auth_service import AuthService
from src.book_metadata import BookMetadataService
from src.catalog_service import CatalogService
from src.library_service import LibraryService


class TestAPILibrary(unittest.TestCase):

    LIB = "/api/v1/library"
    RAT = "/api/v1/ratings"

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
            "Reader One",
            self.PASSWORD
        )

        self.token = self.sessions.issue(
            self.user["id"]
        )

        self.headers = {
            "Authorization": f"Bearer {self.token}"
        }

        data = pd.DataFrame({
            "book_id": [1, 2],
            "goodreads_book_id": [101, 102],
            "title": ["Book One", "Book Two"],
            "authors": ["Author One", "Author Two"],
            "average_rating": [4.2, 4.5],
            "ratings_count": [100, 200],
            "original_publication_year": [2000, 2010],
            "language_code": ["eng", "eng"],
            "image_url": [None, None],
            "small_image_url": [None, None]
        })

        self.catalog = CatalogService(
            BookMetadataService(data)
        )

        app.dependency_overrides[get_session_service] = (
            lambda: self.sessions
        )

        app.dependency_overrides[get_catalog] = (
            lambda: self.catalog
        )

        self.addCleanup(
            app.dependency_overrides.pop,
            get_session_service,
            None
        )

        self.addCleanup(
            app.dependency_overrides.pop,
            get_catalog,
            None
        )

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def get(self, path):

        return self.client.get(
            path,
            headers=self.headers
        )

    def put(self, path, payload):

        return self.client.put(
            path,
            json=payload,
            headers=self.headers
        )

    def delete(self, path):

        return self.client.delete(
            path,
            headers=self.headers
        )

    def set_status(self, book_id, status):

        response = self.put(
            f"{self.LIB}/{book_id}/status",
            {"status": status}
        )

        self.assertEqual(response.status_code, 200)

        return response.json()

    def test_unauthorized_access(self):

        routes = [
            ("GET", self.LIB, None),
            ("PUT", self.LIB + "/1/status",
             {"status": "reading"}),
            ("PUT", self.LIB + "/1/favorite",
             {"is_favorite": True}),
            ("DELETE", self.LIB + "/1", None),
            ("GET", self.RAT, None),
            ("PUT", self.RAT + "/1", {"rating": 5}),
            ("DELETE", self.RAT + "/1", None)
        ]

        for method, url, payload in routes:

            with self.subTest(method=method, url=url):

                kwargs = {}

                if payload is not None:
                    kwargs["json"] = payload

                response = self.client.request(
                    method, url, **kwargs
                )

                self.assertEqual(
                    response.status_code, 401
                )

    def test_admin_access_denied(self):

        admin = self.auth.bootstrap_admin(
            "admin1",
            "Admin One",
            self.PASSWORD
        )

        token = self.sessions.issue(admin["id"])

        headers = {
            "Authorization": f"Bearer {token}"
        }

        response = self.client.get(
            self.LIB, headers=headers
        )

        self.assertEqual(response.status_code, 403)

        response = self.client.put(
            self.RAT + "/1",
            headers=headers,
            json={"rating": 5}
        )

        self.assertEqual(response.status_code, 403)

    def test_empty_library_and_ratings(self):

        self.assertEqual(
            self.get(self.LIB).json(), []
        )

        self.assertEqual(
            self.get(self.RAT).json(), []
        )

    def test_create_and_update_status(self):

        self.set_status(1, "want_to_read")
        self.set_status(1, "reading")

        result = self.set_status(
            1, "completed"
        )

        self.assertEqual(
            result["status"], "completed"
        )

        entries = self.get(self.LIB).json()

        self.assertEqual(len(entries), 1)

    def test_favorite_creates_library_entry(self):

        response = self.put(
            self.LIB + "/1/favorite",
            {"is_favorite": True}
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertTrue(result["is_favorite"])

        self.assertEqual(
            result["status"], "want_to_read"
        )

    def test_status_preserves_favorite(self):

        self.put(
            self.LIB + "/1/favorite",
            {"is_favorite": True}
        )

        result = self.set_status(1, "completed")

        self.assertTrue(result["is_favorite"])

    def test_favorite_preserves_status(self):

        self.set_status(1, "reading")

        response = self.put(
            self.LIB + "/1/favorite",
            {"is_favorite": True}
        )

        self.assertEqual(
            response.json()["status"], "reading"
        )

    def test_remove_favorite(self):

        self.set_status(1, "completed")

        self.put(
            self.LIB + "/1/favorite",
            {"is_favorite": True}
        )

        response = self.put(
            self.LIB + "/1/favorite",
            {"is_favorite": False}
        )

        self.assertEqual(response.status_code, 200)

        self.assertFalse(
            response.json()["is_favorite"]
        )

        self.assertEqual(
            response.json()["status"], "completed"
        )

    def test_unfavorite_missing_entry(self):

        response = self.put(
            self.LIB + "/1/favorite",
            {"is_favorite": False}
        )

        self.assertEqual(response.status_code, 404)

    def test_library_filters(self):

        self.set_status(1, "reading")
        self.set_status(2, "completed")

        self.put(
            self.LIB + "/1/favorite",
            {"is_favorite": True}
        )

        reading = self.get(
            self.LIB + "?status=reading"
        ).json()

        favorites = self.get(
            self.LIB + "?favorites_only=true"
        ).json()

        self.assertEqual(len(reading), 1)
        self.assertEqual(reading[0]["book_id"], 1)

        self.assertEqual(len(favorites), 1)
        self.assertEqual(favorites[0]["book_id"], 1)

    def test_invalid_status(self):

        response = self.put(
            self.LIB + "/1/status",
            {"status": "invalid"}
        )

        self.assertEqual(response.status_code, 422)

    def test_invalid_favorite(self):

        response = self.put(
            self.LIB + "/1/favorite",
            {"is_favorite": "true"}
        )

        self.assertEqual(response.status_code, 422)

    def test_unknown_book(self):

        cases = [
            (
                self.LIB + "/999/status",
                {"status": "reading"}
            ),
            (
                self.LIB + "/999/favorite",
                {"is_favorite": True}
            ),
            (
                self.RAT + "/999",
                {"rating": 5}
            )
        ]

        for path, payload in cases:

            with self.subTest(path=path):

                response = self.put(path, payload)

                self.assertEqual(
                    response.status_code, 404
                )

    def test_create_and_update_rating(self):

        first = self.put(
            self.RAT + "/1",
            {"rating": 3}
        )

        self.assertEqual(first.status_code, 200)

        second = self.put(
            self.RAT + "/1",
            {"rating": 5}
        )

        self.assertEqual(second.status_code, 200)

        ratings = self.get(self.RAT).json()

        self.assertEqual(len(ratings), 1)
        self.assertEqual(ratings[0]["rating"], 5)

    def test_invalid_ratings(self):

        for value in [0, 6, -1, 4.5, True, "5"]:

            with self.subTest(value=value):

                response = self.put(
                    self.RAT + "/1",
                    {"rating": value}
                )

                self.assertEqual(
                    response.status_code, 422
                )

    def test_rating_independent_of_library(self):

        self.put(
            self.RAT + "/1",
            {"rating": 4}
        )

        self.assertEqual(
            self.get(self.LIB).json(), []
        )

        self.set_status(1, "completed")

        entries = self.get(self.LIB).json()

        self.assertEqual(entries[0]["rating"], 4)

    def test_remove_book_preserves_rating(self):

        self.set_status(1, "completed")

        self.put(
            self.RAT + "/1",
            {"rating": 5}
        )

        response = self.delete(
            self.LIB + "/1"
        )

        self.assertEqual(response.status_code, 204)

        self.assertEqual(
            self.get(self.LIB).json(), []
        )

        self.assertEqual(
            self.get(self.RAT).json()[0]["rating"], 5
        )

    def test_remove_rating(self):

        self.set_status(1, "completed")

        self.put(
            self.RAT + "/1",
            {"rating": 4}
        )

        response = self.delete(
            self.RAT + "/1"
        )

        self.assertEqual(response.status_code, 204)

        self.assertEqual(
            self.get(self.RAT).json(), []
        )

        self.assertIsNone(
            self.get(self.LIB).json()[0]["rating"]
        )

    def test_user_data_isolation(self):

        self.set_status(1, "completed")

        self.put(
            self.RAT + "/1",
            {"rating": 5}
        )

        other = self.auth.register(
            "reader2",
            "Reader Two",
            self.PASSWORD
        )

        other_token = self.sessions.issue(
            other["id"]
        )

        headers = {
            "Authorization": f"Bearer {other_token}"
        }

        response = self.client.get(
            self.LIB, headers=headers
        )

        self.assertEqual(response.json(), [])

        response = self.client.get(
            self.RAT, headers=headers
        )

        self.assertEqual(response.json(), [])

        response = self.client.put(
            self.RAT + "/1",
            json={"rating": 1},
            headers=headers
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            self.get(self.RAT).json()[0]["rating"], 5
        )

        self.client.delete(
            self.LIB + "/1",
            headers=headers
        )

        self.assertEqual(
            len(self.get(self.LIB).json()), 1
        )

    def test_reject_external_user_id(self):

        response = self.put(
            self.RAT + "/1",
            {
                "rating": 5,
                "user_id": 999
            }
        )

        self.assertEqual(response.status_code, 422)

    def test_persistence(self):

        self.set_status(1, "reading")

        self.put(
            self.RAT + "/1",
            {"rating": 5}
        )

        reopened = LibraryService(
            Database(self.db.path),
            self.catalog
        )

        entries = reopened.list_library(
            self.user["id"]
        )

        self.assertEqual(entries[0]["status"], "reading")
        self.assertEqual(entries[0]["rating"], 5)


if __name__ == "__main__":
    unittest.main()
