import hashlib
import hmac
import re
import secrets
import sqlite3

from src.database import Database

ITERATIONS = 600_000


class AuthService:

    def __init__(self, database=None):
        self.db = (
            database
            if database is not None
            else Database()
        )
        self.db.initialize()

    @staticmethod
    def hash_password(password):
        salt = secrets.token_bytes(16)

        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            ITERATIONS
        )

        return (
            f"pbkdf2_sha256${ITERATIONS}"
            f"${salt.hex()}${digest.hex()}"
        )

    @staticmethod
    def verify_password(password, stored):
        try:
            algorithm, rounds, salt, expected = (
                stored.split("$")
            )

            if algorithm != "pbkdf2_sha256":
                return False

            rounds = int(rounds)

            if not 1 <= rounds <= 2_000_000:
                return False

            actual = hashlib.pbkdf2_hmac(
                "sha256",
                password.encode("utf-8"),
                bytes.fromhex(salt),
                rounds
            )

            return hmac.compare_digest(
                actual,
                bytes.fromhex(expected)
            )

        except (ValueError, TypeError, AttributeError):
            return False

    @staticmethod
    def validate_registration(username, name, password):

        if not re.fullmatch(
            r"[a-zA-Z0-9_.-]{3,32}", username
        ):
            raise ValueError(
                "Kullanıcı adı 3-32 karakter olmalıdır."
            )

        if not 2 <= len(name) <= 80:
            raise ValueError(
                "Görünen ad 2-80 karakter olmalıdır."
            )

        if not 12 <= len(password) <= 128:
            raise ValueError(
                "Şifre 12-128 karakter olmalıdır."
            )

    def _create_account(
        self, username, name, password, role
    ):
        username = username.strip().lower()
        name = name.strip()

        self.validate_registration(
            username, name, password
        )

        password_hash = self.hash_password(password)

        try:
            with self.db.connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO users (
                        username,
                        display_name,
                        password_hash,
                        role
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (username, name, password_hash, role)
                )
                user_id = cursor.lastrowid

        except sqlite3.IntegrityError as exc:
            raise ValueError(
                "Kullanıcı adı zaten kayıtlı."
            ) from exc

        return self.get_user(user_id)

    def register(self, username, name, password):
        return self._create_account(
            username, name, password, "USER"
        )

    def bootstrap_admin(self, username, name, password):
        # Local installation command only.
        # Do not expose through the public interface.
        return self._create_account(
            username, name, password, "ADMIN"
        )

    def get_user(self, user_id):
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT id, username, display_name,
                       role, is_active, created_at
                FROM users
                WHERE id = ?
                """,
                (int(user_id),)
            ).fetchone()

        return dict(row) if row else None

    def authenticate(self, username, password):

        if len(username) > 128 or len(password) > 128:
            return None

        username = username.strip().lower()

        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT id, password_hash, is_active
                FROM users
                WHERE username = ?
                """,
                (username,)
            ).fetchone()

        if row is None:
            self.hash_password(password)
            return None

        valid = self.verify_password(
            password, row["password_hash"]
        )

        if not valid or not row["is_active"]:
            return None

        user = self.get_user(row["id"])

        return user if user and user["is_active"] else None

    def require_user(self, user_id):
        user = self.get_user(user_id)

        if user is None or not user["is_active"]:
            raise PermissionError(
                "Authentication required."
            )

        return user

    def require_admin(self, user_id):
        user = self.require_user(user_id)

        if user["role"] != "ADMIN":
            raise PermissionError(
                "Administrator access required."
            )

        return user
