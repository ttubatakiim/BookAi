import hashlib
import secrets
import time

from src.auth_service import AuthService


class SessionService:

    def __init__(
        self,
        auth=None,
        ttl_seconds=28800,
        idle_seconds=1800
    ):
        self.auth = auth if auth is not None else AuthService()
        self.db = self.auth.db

        if ttl_seconds <= 0 or idle_seconds <= 0:
            raise ValueError("Invalid session timeout")

        self.ttl_seconds = ttl_seconds
        self.idle_seconds = idle_seconds

        self.initialize()

    def initialize(self):
        with self.db.connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS api_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL,
                    last_seen INTEGER NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id)
                        ON DELETE CASCADE
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_api_sessions_user
                ON api_sessions(user_id)
            """)

    @staticmethod
    def hash_token(token):
        return hashlib.sha256(
            token.encode("utf-8")
        ).hexdigest()

    def issue(self, user_id):
        self.auth.require_user(user_id)

        token = secrets.token_urlsafe(32)
        token_hash = self.hash_token(token)

        now = int(time.time())
        expires_at = now + self.ttl_seconds

        with self.db.connect() as conn:

            conn.execute("""
                DELETE FROM api_sessions
                WHERE expires_at <= ?
                   OR last_seen <= ?
            """, (now, now - self.idle_seconds))

            conn.execute("""
                INSERT INTO api_sessions (
                    token_hash,
                    user_id,
                    created_at,
                    expires_at,
                    last_seen
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                token_hash,
                user_id,
                now,
                expires_at,
                now
            ))

        return token

    def resolve(self, token):

        if not isinstance(token, str) or len(token) != 43:
            return None

        token_hash = self.hash_token(token)
        now = int(time.time())

        with self.db.connect() as conn:

            conn.execute("BEGIN IMMEDIATE")

            row = conn.execute("""
                SELECT user_id, expires_at, last_seen
                FROM api_sessions
                WHERE token_hash = ?
            """, (token_hash,)).fetchone()

            if row is None:
                return None

            if (
                row["expires_at"] <= now
                or row["last_seen"] <= now - self.idle_seconds
            ):
                conn.execute("""
                    DELETE FROM api_sessions
                    WHERE token_hash = ?
                """, (token_hash,))

                return None

            user = conn.execute("""
                SELECT id, username, display_name,
                       role, is_active, created_at
                FROM users
                WHERE id = ? AND is_active = 1
            """, (row["user_id"],)).fetchone()

            if user is None:
                conn.execute("""
                    DELETE FROM api_sessions
                    WHERE token_hash = ?
                """, (token_hash,))

                return None

            conn.execute("""
                UPDATE api_sessions
                SET last_seen = ?
                WHERE token_hash = ?
            """, (now, token_hash))

            return dict(user)

    def revoke(self, token):

        if not isinstance(token, str) or len(token) != 43:
            return False

        with self.db.connect() as conn:
            cursor = conn.execute("""
                DELETE FROM api_sessions
                WHERE token_hash = ?
            """, (self.hash_token(token),))

            return cursor.rowcount > 0
