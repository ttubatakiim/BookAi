import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import pandas as pd

from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.main import app
from api.dependencies.catalog import get_catalog

from src.book_metadata import BookMetadataService
from src.catalog_service import CatalogService


class TestAPIBooks(unittest.TestCase):

    BASE = "/api/v1/books"

    def setUp(self):

        self.data = pd.DataFrame({
            "book_id": [1, 2, 3, 4],
            "goodreads_book_id": [101, 102, 103, 104],
            "title": [
                "Harry Potter",
                "Pride and Prejudice",
                "Harry Potter II",
                "Zeta"
            ],
            "authors": [
                "J.K. Rowling",
                "Jane Austen",
                "J.K. Rowling",
                "Test Author"
            ],
            "average_rating": [4.4, 4.2, 4.5, 4.8],
            "ratings_count": [100, 80, 150, 100],
            "original_publication_year": [
                1997, 1813, None, 2001
            ],
            "language_code": [
                "eng", "eng", None, "fre"
            ],
            "image_url": [
                "https://example.com/1.jpg",
                "https://example.com/2.jpg",
                None,
                "https://example.com/4.jpg"
            ],
            "small_image_url": [
                "https://example.com/s1.jpg",
                None,
                None,
                None
            ]
        })

        self.metadata = BookMetadataService(self.data)
        self.catalog = CatalogService(self.metadata)

        app.dependency_overrides[get_catalog] = (
            lambda: self.catalog
        )

        self.addCleanup(
            app.dependency_overrides.pop,
            get_catalog,
            None
        )

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def request(self, suffix=""):

        response = self.client.get(
            self.BASE + suffix
        )

        self.assertEqual(response.status_code, 200)

        return response.json()

    def ids(self, result):

        return [
            book["book_id"]
            for book in result["items"]
        ]

    def test_default_catalog_order(self):

        result = self.request()

        self.assertEqual(result["total"], 4)
        self.assertEqual(self.ids(result), [3, 1, 4, 2])

    def test_pagination(self):

        first = self.request("?page=1&page_size=2")
        second = self.request("?page=2&page_size=2")

        self.assertEqual(first["total_pages"], 2)
        self.assertEqual(self.ids(first), [3, 1])
        self.assertEqual(self.ids(second), [4, 2])

        self.assertFalse(
            set(self.ids(first)) & set(self.ids(second))
        )

    def test_page_outside_range(self):

        result = self.request("?page=10&page_size=2")

        self.assertEqual(result["items"], [])
        self.assertEqual(result["total"], 4)

    def test_title_search(self):

        result = self.request("?q=Harry")

        self.assertEqual(self.ids(result), [3, 1])

    def test_author_search(self):

        result = self.request("?q=j.k.%20rowling")

        self.assertEqual(result["total"], 2)

    def test_literal_search(self):

        result = self.request("?q=.*")

        self.assertEqual(result["total"], 0)
        self.assertEqual(result["items"], [])
        self.assertEqual(result["total_pages"], 0)

    def test_combined_filters(self):

        result = self.request(
            "?language=eng&min_rating=4.3"
            "&max_rating=4.5&year_from=1990"
        )

        self.assertEqual(self.ids(result), [1])

    def test_rating_sort(self):

        result = self.request("?sort=rating")

        self.assertEqual(
            self.ids(result), [4, 3, 1, 2]
        )

    def test_newest_sort(self):

        result = self.request("?sort=newest")

        self.assertEqual(
            self.ids(result), [4, 1, 2, 3]
        )

    def test_oldest_sort(self):

        result = self.request("?sort=oldest")

        self.assertEqual(
            self.ids(result), [2, 1, 4, 3]
        )

    def test_title_sort(self):

        result = self.request("?sort=title")

        self.assertEqual(
            self.ids(result), [1, 3, 2, 4]
        )

    def test_book_detail(self):

        result = self.request("/3")

        self.assertEqual(result["book_id"], 3)
        self.assertIsNone(result["publication_year"])
        self.assertIsNone(result["language"])
        self.assertIsNone(result["image_url"])

    def test_unknown_book(self):

        response = self.client.get(
            self.BASE + "/99999"
        )

        self.assertEqual(response.status_code, 404)

    def test_popular_books(self):

        result = self.request("/popular?limit=3")

        self.assertEqual(
            [book["book_id"] for book in result],
            [3, 1, 4]
        )

    def test_catalog_filters(self):

        result = self.request("/filters")

        self.assertEqual(result["catalog_size"], 4)
        self.assertEqual(result["unknown_language_count"], 1)
        self.assertEqual(result["min_year"], 1813)
        self.assertEqual(result["max_year"], 2001)

        languages = {
            item["code"]: item["count"]
            for item in result["languages"]
        }

        self.assertEqual(
            languages, {"eng": 2, "fre": 1}
        )

    def test_invalid_parameters(self):

        for query in [
            "?page=0",
            "?page_size=101",
            "?min_rating=6",
            "?max_rating=-1",
            "?min_rating=4.5&max_rating=3",
            "?year_from=2020&year_to=1900",
            "?sort=invalid",
            "/popular?limit=0",
            "/-1"
        ]:

            with self.subTest(query=query):

                response = self.client.get(
                    self.BASE + query
                )

                self.assertEqual(
                    response.status_code, 422
                )

    def test_catalog_not_mutated(self):

        before = self.metadata.books.copy(deep=True)

        self.request("?sort=title")
        self.request("?language=eng")
        self.request("?min_rating=4.5")

        pd.testing.assert_frame_equal(
            before,
            self.metadata.books
        )

    def test_csv_loading_and_cache(self):

        with tempfile.TemporaryDirectory() as folder:

            root = Path(folder)

            raw = root / "data" / "raw"

            raw.mkdir(parents=True)

            self.data.to_csv(
                raw / "books.csv",
                index=False
            )

            get_catalog.cache_clear()

            try:
                with patch(
                    "api.dependencies.catalog.ROOT",
                    root
                ):

                    first = get_catalog()
                    second = get_catalog()

                    self.assertIs(first, second)

                    self.assertEqual(
                        len(first.metadata.books), 4
                    )

            finally:
                get_catalog.cache_clear()

    def test_missing_catalog_file(self):

        with tempfile.TemporaryDirectory() as folder:

            get_catalog.cache_clear()

            try:
                with patch(
                    "api.dependencies.catalog.ROOT",
                    Path(folder)
                ):

                    with self.assertRaises(
                        HTTPException
                    ) as error:

                        get_catalog()

                    self.assertEqual(
                        error.exception.status_code, 503
                    )

            finally:
                get_catalog.cache_clear()


if __name__ == "__main__":
    unittest.main()
