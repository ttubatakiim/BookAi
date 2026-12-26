class LibraryService:

    STATUSES = {
        "want_to_read",
        "reading",
        "completed"
    }

    LIBRARY_QUERY = """
        SELECT l.book_id,
               l.status,
               l.is_favorite,
               l.updated_at,
               r.rating
        FROM library l
        LEFT JOIN ratings r
            ON l.user_id = r.user_id
            AND l.book_id = r.book_id
        WHERE l.user_id = ?
    """

    def __init__(self, database, catalog):
        self.db = database
        self.catalog = catalog

    def require_book(self, book_id):

        book = self.catalog.get_book(book_id)

        if book is None:
            raise LookupError("Book not found")

        return book

    def enrich_library(self, row):

        result = dict(row)

        result["is_favorite"] = bool(
            result["is_favorite"]
        )

        result["book"] = self.catalog.get_book(
            result["book_id"]
        )

        return result

    def list_library(
        self,
        user_id,
        status=None,
        favorites_only=False
    ):

        query = self.LIBRARY_QUERY
        params = [user_id]

        if status is not None:

            if status not in self.STATUSES:
                raise ValueError("Invalid reading status")

            query += " AND l.status = ?"
            params.append(status)

        if favorites_only:
            query += " AND l.is_favorite = 1"

        query += """
            ORDER BY l.updated_at DESC, l.book_id ASC
        """

        with self.db.connect() as conn:
            rows = conn.execute(
                query, params
            ).fetchall()

        return [
            self.enrich_library(row)
            for row in rows
        ]

    def set_status(
        self, user_id, book_id, status
    ):

        self.require_book(book_id)

        if status not in self.STATUSES:
            raise ValueError("Invalid reading status")

        with self.db.connect() as conn:

            conn.execute("""
                INSERT INTO library (
                    user_id,
                    book_id,
                    status
                )
                VALUES (?, ?, ?)

                ON CONFLICT(user_id, book_id)
                DO UPDATE SET
                    status = excluded.status,
                    updated_at = CURRENT_TIMESTAMP
            """, (user_id, book_id, status))

            row = conn.execute(
                self.LIBRARY_QUERY
                + " AND l.book_id = ?",
                (user_id, book_id)
            ).fetchone()

        return self.enrich_library(row)

    def set_favorite(
        self, user_id, book_id, is_favorite
    ):

        self.require_book(book_id)

        if not isinstance(is_favorite, bool):
            raise ValueError("Invalid favorite value")

        with self.db.connect() as conn:

            if is_favorite:

                conn.execute("""
                    INSERT INTO library (
                        user_id,
                        book_id,
                        is_favorite
                    )
                    VALUES (?, ?, 1)

                    ON CONFLICT(user_id, book_id)
                    DO UPDATE SET
                        is_favorite = 1,
                        updated_at = CURRENT_TIMESTAMP
                """, (user_id, book_id))

            else:

                conn.execute("""
                    UPDATE library
                    SET is_favorite = 0,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE user_id = ?
                      AND book_id = ?
                """, (user_id, book_id))

            row = conn.execute(
                self.LIBRARY_QUERY
                + " AND l.book_id = ?",
                (user_id, book_id)
            ).fetchone()

            if row is None:
                raise LookupError("Library entry not found")

        return self.enrich_library(row)

    def remove_book(self, user_id, book_id):

        with self.db.connect() as conn:

            cursor = conn.execute("""
                DELETE FROM library
                WHERE user_id = ?
                  AND book_id = ?
            """, (user_id, book_id))

            return cursor.rowcount > 0

    def set_rating(self, user_id, book_id, rating):

        self.require_book(book_id)

        if type(rating) is not int or not 1 <= rating <= 5:
            raise ValueError("Invalid rating")

        with self.db.connect() as conn:

            conn.execute("""
                INSERT INTO ratings (
                    user_id,
                    book_id,
                    rating
                )
                VALUES (?, ?, ?)

                ON CONFLICT(user_id, book_id)
                DO UPDATE SET
                    rating = excluded.rating,
                    updated_at = CURRENT_TIMESTAMP
            """, (user_id, book_id, rating))

            row = conn.execute("""
                SELECT book_id, rating, updated_at
                FROM ratings
                WHERE user_id = ?
                  AND book_id = ?
            """, (user_id, book_id)).fetchone()

        result = dict(row)
        result["book"] = self.catalog.get_book(book_id)

        return result

    def list_ratings(self, user_id):

        with self.db.connect() as conn:

            rows = conn.execute("""
                SELECT book_id, rating, updated_at
                FROM ratings
                WHERE user_id = ?
                ORDER BY updated_at DESC, book_id ASC
            """, (user_id,)).fetchall()

        results = []

        for row in rows:

            result = dict(row)

            result["book"] = self.catalog.get_book(
                result["book_id"]
            )

            results.append(result)

        return results

    def remove_rating(self, user_id, book_id):

        with self.db.connect() as conn:

            cursor = conn.execute("""
                DELETE FROM ratings
                WHERE user_id = ?
                  AND book_id = ?
            """, (user_id, book_id))

            return cursor.rowcount > 0
