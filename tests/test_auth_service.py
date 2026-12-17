import tempfile
import unittest
from pathlib import Path

from src.database import Database
from src.auth_service import AuthService


class TestAuthService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()

        cls.db = Database(
            Path(cls.temp.name) / "test.db"
        )

        cls.auth = AuthService(cls.db)
        cls.password = "Test-Password-2026!"

        cls.user = cls.auth.register(
            "reader", "Test Reader", cls.password
        )

        cls.admin = cls.auth.bootstrap_admin(
            "admin", "Test Admin", cls.password
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_default_role(self):
        self.assertEqual(
            self.user["role"], "USER"
        )

    def test_admin_role(self):
        self.assertEqual(
            self.admin["role"], "ADMIN"
        )

    def test_valid_login(self):
        result = self.auth.authenticate(
            "reader", self.password
        )
        self.assertEqual(
            result["id"], self.user["id"]
        )

    def test_invalid_password(self):
        self.assertIsNone(
            self.auth.authenticate(
                "reader", "incorrect-password"
            )
        )

    def test_unknown_user(self):
        self.assertIsNone(
            self.auth.authenticate(
                "unknown", self.password
            )
        )

    def test_admin_access(self):
        result = self.auth.require_admin(
            self.admin["id"]
        )
        self.assertEqual(result["role"], "ADMIN")

    def test_reader_admin_access_denied(self):
        with self.assertRaises(PermissionError):
            self.auth.require_admin(
                self.user["id"]
            )

    def test_duplicate_username(self):
        with self.assertRaises(ValueError):
            self.auth.register(
                "READER", "Another Reader",
                self.password
            )

    def test_short_password(self):
        with self.assertRaises(ValueError):
            self.auth.register(
                "newreader", "New Reader", "short"
            )

    def test_invalid_username(self):
        with self.assertRaises(ValueError):
            self.auth.register(
                "bad user!", "Bad User",
                self.password
            )

    def test_password_not_plaintext(self):
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT password_hash FROM users
                WHERE id = ?
                """,
                (self.user["id"],)
            ).fetchone()

        self.assertNotEqual(
            row["password_hash"], self.password
        )
        self.assertTrue(
            self.auth.verify_password(
                self.password, row["password_hash"]
            )
        )

    def test_unique_password_salts(self):
        first = self.auth.hash_password(self.password)
        second = self.auth.hash_password(self.password)
        self.assertNotEqual(first, second)

    def test_password_hash_not_exposed(self):
        user = self.auth.get_user(self.user["id"])
        self.assertNotIn("password_hash", user)

    def test_sql_injection_login(self):
        self.assertIsNone(
            self.auth.authenticate(
                "' OR 1=1 --", self.password
            )
        )

    def test_disabled_account(self):
        account = self.auth.register(
            "disabled", "Disabled User",
            self.password
        )

        with self.db.connect() as conn:
            conn.execute(
                "UPDATE users SET is_active=0 WHERE id=?",
                (account["id"],)
            )

        self.assertIsNone(
            self.auth.authenticate(
                "disabled", self.password
            )
        )

        with self.assertRaises(PermissionError):
            self.auth.require_user(account["id"])

    def test_default_model_setting(self):
        self.assertEqual(
            self.db.get_setting("default_model"),
            "adaptive_weighted_balanced"
        )


if __name__ == "__main__":
    unittest.main()
