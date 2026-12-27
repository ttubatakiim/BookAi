import tempfile
import time
import unittest

from pathlib import Path

from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient

from api.main import app
from api.session_service import SessionService

from api.dependencies.auth import (
    get_session_service,
    require_admin,
    require_reader
)

from src.database import Database
from src.auth_service import AuthService


class TestAPIAuth(unittest.TestCase):

    PREFIX = "/api/v1/auth"
    PASSWORD = "BookAI-Test-Password-123"

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.db = Database(
            Path(self.temp.name) / "test.db"
        )

        self.auth = AuthService(self.db)

        self.sessions = SessionService(self.auth)

        self.reader = self.auth.register(
            "reader1",
            "Test Reader",
            self.PASSWORD
        )

        app.dependency_overrides[get_session_service] = (
            lambda: self.sessions
        )

        self.addCleanup(
            app.dependency_overrides.pop,
            get_session_service,
            None
        )

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def login(self, username="reader1", password=None):

        response = self.client.post(
            self.PREFIX + "/login",
            json={
                "username": username,
                "password": password or self.PASSWORD
            }
        )

        self.assertEqual(
            response.status_code, 200
        )

        return response.json()["access_token"]

    @staticmethod
    def headers(token):
        return {
            "Authorization": f"Bearer {token}"
        }

    def role_client(self):

        probe = FastAPI()

        probe.dependency_overrides[
            get_session_service
        ] = lambda: self.sessions

        @probe.get("/admin")
        def admin(user=Depends(require_admin)):
            return {"role": user["role"]}

        @probe.get("/reader")
        def reader(user=Depends(require_reader)):
            return {"role": user["role"]}

        client = TestClient(probe)
        self.addCleanup(client.close)

        return client

    def test_register_success(self):

        response = self.client.post(
            self.PREFIX + "/register",
            json={
                "username": "newreader",
                "display_name": "New Reader",
                "password": self.PASSWORD
            }
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["role"], "USER")

        self.assertNotIn(
            "password_hash", response.json()
        )

    def test_duplicate_username(self):

        response = self.client.post(
            self.PREFIX + "/register",
            json={
                "username": "reader1",
                "display_name": "Another Reader",
                "password": self.PASSWORD
            }
        )

        self.assertEqual(response.status_code, 400)

    def test_register_rejects_admin_role(self):

        response = self.client.post(
            self.PREFIX + "/register",
            json={
                "username": "fakeadmin",
                "display_name": "Fake Admin",
                "password": self.PASSWORD,
                "role": "ADMIN"
            }
        )

        self.assertEqual(response.status_code, 422)

        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT id FROM users WHERE username = ?",
                ("fakeadmin",)
            ).fetchone()

        self.assertIsNone(row)

    def test_short_password_not_exposed(self):

        password = "short123"

        response = self.client.post(
            self.PREFIX + "/register",
            json={
                "username": "testreader",
                "display_name": "Test Reader",
                "password": password
            }
        )

        self.assertEqual(response.status_code, 422)

        self.assertNotIn(
            password, response.text
        )

    def test_login_success(self):

        response = self.client.post(
            self.PREFIX + "/login",
            json={
                "username": "reader1",
                "password": self.PASSWORD
            }
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["token_type"], "bearer")
        self.assertEqual(data["user"]["role"], "USER")
        self.assertEqual(len(data["access_token"]), 43)

        self.assertNotIn(
            "password_hash", data["user"]
        )

        self.assertEqual(
            response.headers["cache-control"],
            "no-store"
        )

    def test_wrong_password(self):

        response = self.client.post(
            self.PREFIX + "/login",
            json={
                "username": "reader1",
                "password": "incorrect-password"
            }
        )

        self.assertEqual(response.status_code, 401)

    def test_unknown_user(self):

        response = self.client.post(
            self.PREFIX + "/login",
            json={
                "username": "unknown",
                "password": self.PASSWORD
            }
        )

        self.assertEqual(response.status_code, 401)

    def test_profile_without_token(self):

        response = self.client.get(
            self.PREFIX + "/me"
        )

        self.assertEqual(response.status_code, 401)

    def test_profile_invalid_token(self):

        response = self.client.get(
            self.PREFIX + "/me",
            headers=self.headers("x" * 43)
        )

        self.assertEqual(response.status_code, 401)

    def test_profile_valid_token(self):

        token = self.login()

        response = self.client.get(
            self.PREFIX + "/me",
            headers=self.headers(token)
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["id"], self.reader["id"]
        )

        self.assertEqual(
            response.json()["username"], "reader1"
        )

    def test_token_hash_storage(self):

        token = self.login()

        with self.db.connect() as conn:
            row = conn.execute("""
                SELECT token_hash
                FROM api_sessions
            """).fetchone()

        self.assertNotEqual(
            row["token_hash"], token
        )

        self.assertEqual(
            row["token_hash"],
            self.sessions.hash_token(token)
        )

    def test_unique_session_tokens(self):

        first = self.login()
        second = self.login()

        self.assertNotEqual(first, second)

    def test_expired_session(self):

        token = self.login()

        with self.db.connect() as conn:
            conn.execute("""
                UPDATE api_sessions
                SET expires_at = ?
                WHERE token_hash = ?
            """, (
                int(time.time()) - 1,
                self.sessions.hash_token(token)
            ))

        response = self.client.get(
            self.PREFIX + "/me",
            headers=self.headers(token)
        )

        self.assertEqual(response.status_code, 401)

    def test_idle_session_expiration(self):

        token = self.login()

        with self.db.connect() as conn:
            conn.execute("""
                UPDATE api_sessions
                SET last_seen = ?
                WHERE token_hash = ?
            """, (
                int(time.time())
                - self.sessions.idle_seconds - 10,
                self.sessions.hash_token(token)
            ))

        response = self.client.get(
            self.PREFIX + "/me",
            headers=self.headers(token)
        )

        self.assertEqual(response.status_code, 401)

    def test_logout_revokes_token(self):

        token = self.login()

        response = self.client.post(
            self.PREFIX + "/logout",
            headers=self.headers(token)
        )

        self.assertEqual(response.status_code, 204)

        response = self.client.get(
            self.PREFIX + "/me",
            headers=self.headers(token)
        )

        self.assertEqual(response.status_code, 401)

    def test_disabled_user(self):

        token = self.login()

        with self.db.connect() as conn:
            conn.execute("""
                UPDATE users
                SET is_active = 0
                WHERE id = ?
            """, (self.reader["id"],))

        response = self.client.get(
            self.PREFIX + "/me",
            headers=self.headers(token)
        )

        self.assertEqual(response.status_code, 401)

        response = self.client.post(
            self.PREFIX + "/login",
            json={
                "username": "reader1",
                "password": self.PASSWORD
            }
        )

        self.assertEqual(response.status_code, 401)

    def test_reader_role_permissions(self):

        token = self.login()
        client = self.role_client()

        response = client.get(
            "/admin",
            headers=self.headers(token)
        )

        self.assertEqual(response.status_code, 403)

        response = client.get(
            "/reader",
            headers=self.headers(token)
        )

        self.assertEqual(response.status_code, 200)

    def test_admin_role_permissions(self):

        self.auth.bootstrap_admin(
            "admin1",
            "Test Admin",
            self.PASSWORD
        )

        token = self.login(username="admin1")
        client = self.role_client()

        response = client.get(
            "/admin",
            headers=self.headers(token)
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["role"], "ADMIN")

        response = client.get(
            "/reader",
            headers=self.headers(token)
        )

        self.assertEqual(response.status_code, 403)


if __name__ == "__main__":
    unittest.main()
