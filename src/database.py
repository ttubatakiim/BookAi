import sqlite3
from pathlib import Path
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data/app/bookai.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL COLLATE NOCASE UNIQUE,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'USER'
        CHECK(role IN ('USER', 'ADMIN')),
    is_active INTEGER NOT NULL DEFAULT 1
        CHECK(is_active IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS library (
    user_id INTEGER NOT NULL,
    book_id INTEGER NOT NULL CHECK(book_id > 0),
    status TEXT NOT NULL DEFAULT 'want_to_read'
        CHECK(status IN (
            'want_to_read', 'reading', 'completed'
        )),
    is_favorite INTEGER NOT NULL DEFAULT 0
        CHECK(is_favorite IN (0, 1)),
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(user_id, book_id),
    FOREIGN KEY(user_id) REFERENCES users(id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ratings (
    user_id INTEGER NOT NULL,
    book_id INTEGER NOT NULL CHECK(book_id > 0),
    rating INTEGER NOT NULL
        CHECK(rating BETWEEN 1 AND 5),
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(user_id, book_id),
    FOREIGN KEY(user_id) REFERENCES users(id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

INSERT OR IGNORE INTO settings (key, value)
VALUES ('default_model', 'adaptive_weighted_balanced');
"""


class Database:

    def __init__(self, path=DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(
            parents=True, exist_ok=True
        )

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(
            self.path, timeout=10
        )
        conn.row_factory = sqlite3.Row

        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")

            yield conn
            conn.commit()

        except Exception:
            conn.rollback()
            raise

        finally:
            conn.close()

    def initialize(self):
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)

    def get_setting(self, key, default=None):
        with self.connect() as conn:
            row = conn.execute(
                "SELECT value FROM settings WHERE key = ?",
                (key,)
            ).fetchone()

        return row["value"] if row else default


if __name__ == "__main__":
    db = Database()
    db.initialize()

    print("BOOKAI DATABASE INITIALIZED")
    print("Database:", db.path)

    with db.connect() as conn:
        tables = conn.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'table'
            AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()

        for table in tables:
            print("Table:", table["name"])

    print("Default model:",
          db.get_setting("default_model"))
