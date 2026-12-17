from pathlib import Path

import pandas as pd


class BookMetadataService:

    REQUIRED_COLUMNS = [
        "book_id",
        "goodreads_book_id",
        "title",
        "authors",
        "average_rating",
        "ratings_count",
        "original_publication_year",
        "language_code",
        "image_url",
        "small_image_url"
    ]

    def __init__(self, books):

        missing = set(
            self.REQUIRED_COLUMNS
        ) - set(books.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        self.books = books.copy()

        if self.books.book_id.isna().any():
            raise ValueError("Missing book identifiers.")

        if not self.books.book_id.is_unique:
            raise ValueError("Duplicate book identifiers.")

        self.books = self.books.set_index(
            "book_id",
            drop=False
        )

    @classmethod
    def from_csv(
        cls,
        path="data/raw/books.csv"
    ):

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        books = pd.read_csv(
            path,
            dtype={
                "isbn": "string"
            }
        )

        return cls(books)

    @staticmethod
    def optional_text(value):

        if pd.isna(value):
            return None

        return str(value)

    @staticmethod
    def optional_number(value):

        if pd.isna(value):
            return None

        return int(value)

    def get_book(self, book_id):

        book_id = int(book_id)

        if book_id not in self.books.index:
            return None

        row = self.books.loc[book_id]

        return {
            "book_id": book_id,
            "goodreads_book_id":
                int(row.goodreads_book_id),
            "title":
                str(row.title),
            "authors":
                str(row.authors),
            "average_rating":
                float(row.average_rating),
            "ratings_count":
                int(row.ratings_count),
            "publication_year":
                self.optional_number(
                    row.original_publication_year
                ),
            "language":
                self.optional_text(
                    row.language_code
                ),
            "image_url":
                self.optional_text(
                    row.image_url
                ),
            "small_image_url":
                self.optional_text(
                    row.small_image_url
                ),
            "goodreads_url": (
                "https://www.goodreads.com/book/show/"
                + str(int(row.goodreads_book_id))
            )
        }

    def get_books(self, book_ids):

        results = []

        for book_id in book_ids:

            book = self.get_book(book_id)

            if book is None:
                raise KeyError(
                    f"Unknown book: {book_id}"
                )

            results.append(book)

        return results

    def enrich_recommendations(
        self,
        recommendation
    ):

        result = recommendation.copy()

        books = self.get_books(
            result["book_ids"]
        )

        result["books"] = [
            {
                "rank": rank,
                **book
            }
            for rank, book in enumerate(
                books, start=1
            )
        ]

        return result

    def enrich_history(self, history):

        columns = [
            "book_id",
            "title",
            "authors",
            "image_url",
            "average_rating"
        ]

        metadata = self.books[
            columns
        ].reset_index(drop=True)

        return history.merge(
            metadata,
            on="book_id",
            how="left",
            sort=False,
            validate="many_to_one"
        )

    def search(self, query, limit=20):

        query = str(query).strip()

        if limit < 0:
            raise ValueError("Invalid search limit.")

        if not query or limit == 0:
            return []

        mask = (
            self.books.title.str.contains(
                query,
                case=False,
                regex=False,
                na=False
            )
            |
            self.books.authors.str.contains(
                query,
                case=False,
                regex=False,
                na=False
            )
        )

        matched = self.books.loc[
            mask
        ].reset_index(drop=True)

        matched = matched.sort_values(
            ["ratings_count", "book_id"],
            ascending=[False, True]
        ).head(limit)

        return self.get_books(
            matched.book_id.tolist()
        )

    def popular_books(self, limit=10):

        if limit < 0:
            raise ValueError("Invalid limit.")

        ranked = self.books.reset_index(
            drop=True
        ).sort_values(
            ["ratings_count", "book_id"],
            ascending=[False, True]
        )

        return self.get_books(
            ranked.head(limit).book_id.tolist()
        )
