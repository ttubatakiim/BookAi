import unittest
import tempfile

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.dependencies.auth import get_session_service
from api.dependencies.catalog import get_catalog
from api.session_service import SessionService

from src.database import Database
from src.auth_service import AuthService
from src.recommendation_service import MODEL_NAMES


BASE = "/api/v1/admin"

PASSWORD = "TestPassword123!"


class FakeCatalog:

    def filters(self):
        return {"catalog_size": 10000}


class TestAdminAPI(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        self.db = Database(
            self.root / "test.db"
        )

        self.auth = AuthService(self.db)
        self.sessions = SessionService(self.auth)

        self.admin = self.auth.bootstrap_admin(
            "testadmin",
            "Test Administrator",
            PASSWORD
        )

        self.reader = self.auth.register(
            "testreader",
            "Test Reader",
            PASSWORD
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

        self.client = TestClient(app)

        self.addCleanup(self.client.close)

        self.admin_headers = self.login("testadmin")
        self.reader_headers = self.login("testreader")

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

        data = response.json()

        token = (
            data.get("access_token")
            or data.get("token")
        )

        self.assertIsInstance(token, str)
        self.assertTrue(token)

        return {
            "Authorization": f"Bearer {token}"
        }

    def admin_get(self, path):

        return self.client.get(
            BASE + path,
            headers=self.admin_headers
        )

    def verify_protected_endpoints(
        self, headers, expected
    ):

        paths = [
            ("GET", "/dashboard", None),
            ("GET", "/users", None),
            ("GET", "/models", None),
            ("GET", "/settings", None),
            ("GET", "/experiments", None),
            ("GET", "/performance", None),
            (
                "PATCH",
                f"/users/{self.reader['id']}/status",
                {"is_active": False}
            ),
            (
                "PUT",
                "/settings/default-model",
                {"model": "cosine_cf"}
            )
        ]

        for method, path, payload in paths:

            with self.subTest(
                method=method, path=path
            ):

                response = self.client.request(
                    method,
                    BASE + path,
                    headers=headers,
                    json=payload
                )

                self.assertEqual(
                    response.status_code,
                    expected,
                    response.text
                )

    def test_unauthenticated_access(self):

        self.verify_protected_endpoints(
            {}, 401
        )

    def test_reader_access_denied(self):

        self.verify_protected_endpoints(
            self.reader_headers, 403
        )

    def test_admin_dashboard(self):

        response = self.admin_get("/dashboard")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["accounts"]["total"], 2
        )

        self.assertEqual(
            data["accounts"]["administrators"], 1
        )

        self.assertEqual(
            data["accounts"]["readers"], 1
        )

        self.assertEqual(
            data["accounts"]["active"], 2
        )

        self.assertEqual(
            data["catalog_size"], 10000
        )

        self.assertEqual(
            data["model_count"], 6
        )

    def test_dashboard_library_statistics(self):

        with self.db.connect() as conn:

            conn.execute(
                """
                INSERT INTO library (
                    user_id, book_id,
                    status, is_favorite
                )
                VALUES (?, 1, 'completed', 1)
                """,
                (self.reader["id"],)
            )

            conn.execute(
                """
                INSERT INTO ratings (
                    user_id, book_id, rating
                )
                VALUES (?, 1, 5)
                """,
                (self.reader["id"],)
            )

        response = self.admin_get("/dashboard")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["library"]["total"], 1
        )

        self.assertEqual(
            data["library"]["favorites"], 1
        )

        self.assertEqual(
            data["library"]["completed"], 1
        )

        self.assertEqual(
            data["ratings"]["total"], 1
        )

        self.assertEqual(
            data["ratings"]["average_rating"], 5
        )

    def test_empty_ratings(self):

        response = self.admin_get("/dashboard")

        self.assertEqual(response.status_code, 200)

        data = response.json()["ratings"]

        self.assertEqual(data["total"], 0)

        self.assertIsNone(
            data["average_rating"]
        )

    def test_list_users(self):

        response = self.admin_get("/users")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["total"], 2)

        self.assertEqual(len(data["items"]), 2)

    def test_user_pagination(self):

        response = self.admin_get(
            "/users?page=1&page_size=1"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(len(data["items"]), 1)

        self.assertEqual(data["total"], 2)

        self.assertEqual(data["total_pages"], 2)

        second = self.admin_get(
            "/users?page=2&page_size=1"
        )

        self.assertEqual(second.status_code, 200)

        self.assertNotEqual(
            data["items"][0]["id"],
            second.json()["items"][0]["id"]
        )

    def test_user_search(self):

        response = self.admin_get(
            "/users?q=TestReader"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["total"], 1)

        self.assertEqual(
            data["items"][0]["username"],
            "testreader"
        )

    def test_role_filter(self):

        response = self.admin_get(
            "/users?role=ADMIN"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["total"], 1)

        self.assertEqual(
            data["items"][0]["role"],
            "ADMIN"
        )

    def test_active_filter(self):

        response = self.admin_get(
            "/users?active=false"
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["total"], 0
        )

    def test_no_sensitive_user_fields(self):

        response = self.admin_get("/users")

        self.assertEqual(response.status_code, 200)

        expected = {
            "id",
            "username",
            "display_name",
            "role",
            "is_active",
            "created_at"
        }

        for user in response.json()["items"]:

            self.assertEqual(
                set(user), expected
            )

    def test_invalid_pagination(self):

        response = self.admin_get(
            "/users?page_size=101"
        )

        self.assertEqual(response.status_code, 422)

    def test_deactivate_reader(self):

        response = self.client.patch(
            BASE + f"/users/{self.reader['id']}/status",
            headers=self.admin_headers,
            json={"is_active": False}
        )

        self.assertEqual(response.status_code, 200)

        self.assertFalse(
            response.json()["is_active"]
        )

        current = self.auth.get_user(
            self.reader["id"]
        )

        self.assertFalse(current["is_active"])

        filtered = self.admin_get(
            "/users?active=false"
        )

        self.assertEqual(
            filtered.json()["total"], 1
        )

    def test_deactivation_revokes_sessions(self):

        response = self.client.patch(
            BASE + f"/users/{self.reader['id']}/status",
            headers=self.admin_headers,
            json={"is_active": False}
        )

        self.assertEqual(response.status_code, 200)

        response = self.client.get(
            "/api/v1/auth/me",
            headers=self.reader_headers
        )

        self.assertEqual(response.status_code, 401)

        with self.db.connect() as conn:

            count = conn.execute(
                """
                SELECT COUNT(*) AS total
                FROM api_sessions
                WHERE user_id = ?
                """,
                (self.reader["id"],)
            ).fetchone()["total"]

        self.assertEqual(count, 0)

    def test_reactivate_reader(self):

        path = (
            BASE
            + f"/users/{self.reader['id']}/status"
        )

        disabled = self.client.patch(
            path,
            headers=self.admin_headers,
            json={"is_active": False}
        )

        self.assertEqual(disabled.status_code, 200)

        enabled = self.client.patch(
            path,
            headers=self.admin_headers,
            json={"is_active": True}
        )

        self.assertEqual(enabled.status_code, 200)

        self.assertTrue(
            enabled.json()["is_active"]
        )

        old_session = self.client.get(
            "/api/v1/auth/me",
            headers=self.reader_headers
        )

        self.assertEqual(
            old_session.status_code, 401
        )

        new_headers = self.login("testreader")

        new_session = self.client.get(
            "/api/v1/auth/me",
            headers=new_headers
        )

        self.assertEqual(
            new_session.status_code, 200
        )

    def test_admin_status_protection(self):

        response = self.client.patch(
            BASE + f"/users/{self.admin['id']}/status",
            headers=self.admin_headers,
            json={"is_active": False}
        )

        self.assertEqual(response.status_code, 403)

    def test_unknown_user(self):

        response = self.client.patch(
            BASE + "/users/999999/status",
            headers=self.admin_headers,
            json={"is_active": False}
        )

        self.assertEqual(response.status_code, 404)

    def test_invalid_status_payload(self):

        response = self.client.patch(
            BASE + f"/users/{self.reader['id']}/status",
            headers=self.admin_headers,
            json={"is_active": "false"}
        )

        self.assertEqual(response.status_code, 422)

    def test_list_models(self):

        response = self.admin_get("/models")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["model_count"], 6)

        self.assertEqual(
            {
                model["id"]
                for model in data["models"]
            },
            set(MODEL_NAMES)
        )

        defaults = [
            model for model in data["models"]
            if model["is_default"]
        ]

        self.assertEqual(len(defaults), 1)

    def test_default_settings(self):

        response = self.admin_get("/settings")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["default_model"],
            "adaptive_weighted_balanced"
        )

    def test_update_default_model(self):

        response = self.client.put(
            BASE + "/settings/default-model",
            headers=self.admin_headers,
            json={"model": "implicit_als"}
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            self.db.get_setting("default_model"),
            "implicit_als"
        )

        settings = self.admin_get("/settings")

        self.assertEqual(
            settings.json()["default_model"],
            "implicit_als"
        )

    def test_invalid_model(self):

        response = self.client.put(
            BASE + "/settings/default-model",
            headers=self.admin_headers,
            json={"model": "unknown_model"}
        )

        self.assertEqual(response.status_code, 422)

        self.assertEqual(
            self.db.get_setting("default_model"),
            "adaptive_weighted_balanced"
        )

    def test_experiment_reports(self):

        path = (
            self.root
            / "final_verification_results.csv"
        )

        path.write_text(
            "model,ndcg@10\n"
            "cosine_cf,0.278988\n"
            "implicit_als,0.290852\n",
            encoding="utf-8"
        )

        with patch(
            "api.routers.admin.REPORTS",
            self.root
        ):

            response = self.admin_get(
                "/experiments"
            )

        self.assertEqual(response.status_code, 200)

        report = response.json()["reports"][
            "final_comparison"
        ]

        self.assertTrue(report["available"])

        self.assertEqual(report["row_count"], 2)

        self.assertAlmostEqual(
            report["rows"][0]["ndcg@10"],
            0.278988
        )

    def test_missing_reports(self):

        with patch(
            "api.routers.admin.REPORTS",
            self.root
        ):

            response = self.admin_get(
                "/experiments"
            )

        self.assertEqual(response.status_code, 200)

        report = response.json()["reports"][
            "final_comparison"
        ]

        self.assertFalse(report["available"])

        self.assertEqual(report["rows"], [])

    def test_performance_reports(self):

        path = (
            self.root
            / "performance_benchmark_summary.csv"
        )

        path.write_text(
            "model,mean_latency_ms\n"
            "cosine_cf,1.823953\n",
            encoding="utf-8"
        )

        with patch(
            "api.routers.admin.REPORTS",
            self.root
        ):

            response = self.admin_get(
                "/performance"
            )

        self.assertEqual(response.status_code, 200)

        report = response.json()["reports"][
            "benchmark"
        ]

        self.assertTrue(report["available"])

        self.assertAlmostEqual(
            report["rows"][0]["mean_latency_ms"],
            1.823953
        )


if __name__ == "__main__":
    unittest.main()