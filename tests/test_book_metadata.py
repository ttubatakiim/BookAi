import unittest
import pandas as pd

from src.book_metadata import BookMetadataService


class TestBookMetadata(unittest.TestCase):

    def setUp(self):

        self.data = pd.DataFrame({
            "book_id": [1, 2, 3],
            "goodreads_book_id": [101, 102, 103],
            "title": [
                "Harry Potter",
                "Pride and Prejudice",
                "Harry Potter II"
            ],
            "authors": [
                "J.K. Rowling",
                "Jane Austen",
                "J.K. Rowling"
            ],
            "average_rating": [4.4, 4.2, 4.5],
            "ratings_count": [1000, 800, 1500],
            "original_publication_year": [
                1997, 1813, None
            ],
            "language_code": [
                "eng", "eng", None
            ],
            "image_url": [
                "https://example.com/1.jpg",
                "https://example.com/2.jpg",
                None
            ],
            "small_image_url": [
                "https://example.com/s1.jpg",
                "https://example.com/s2.jpg",
                None
            ]
        })

        self.service = BookMetadataService(
            self.data
        )

    def test_catalog_size(self):

        self.assertEqual(
            len(self.service.books), 3
        )

    def test_get_book(self):

        book = self.service.get_book(1)

        self.assertEqual(
            book["title"], "Harry Potter"
        )

        self.assertEqual(
            book["publication_year"], 1997
        )

    def test_unknown_book(self):

        self.assertIsNone(
            self.service.get_book(999)
        )

    def test_missing_year(self):

        self.assertIsNone(
            self.service.get_book(3)
            ["publication_year"]
        )

    def test_missing_language(self):

        self.assertIsNone(
            self.service.get_book(3)
            ["language"]
        )

    def test_missing_image(self):

        self.assertIsNone(
            self.service.get_book(3)
            ["image_url"]
        )

    def test_get_books_preserves_order(self):

        books = self.service.get_books(
            [3, 1, 2]
        )

        self.assertEqual(
            [b["book_id"] for b in books],
            [3, 1, 2]
        )

    def test_unknown_book_in_list(self):

        with self.assertRaises(KeyError):

            self.service.get_books(
                [1, 999]
            )

    def test_enrich_recommendations(self):

        original = {
            "book_ids": [3, 1, 2]
        }

        result = (
            self.service.enrich_recommendations(
                original
            )
        )

        self.assertEqual(
            [b["rank"] for b in result["books"]],
            [1, 2, 3]
        )

        self.assertEqual(
            [b["book_id"] for b in result["books"]],
            [3, 1, 2]
        )

        self.assertNotIn(
            "books", original
        )

    def test_enrich_history(self):

        history = pd.DataFrame({
            "book_id": [2, 1],
            "rating": [5, 4]
        })

        result = (
            self.service.enrich_history(history)
        )

        self.assertEqual(
            result.book_id.tolist(),
            [2, 1]
        )

        self.assertEqual(
            result.rating.tolist(),
            [5, 4]
        )

    def test_title_search(self):

        books = self.service.search(
            "Harry Potter"
        )

        self.assertEqual(
            [b["book_id"] for b in books],
            [3, 1]
        )

    def test_author_search(self):

        books = self.service.search(
            "j.k. rowling"
        )

        self.assertEqual(len(books), 2)

    def test_literal_search(self):

        self.assertEqual(
            self.service.search(".*"),
            []
        )

    def test_empty_search(self):

        self.assertEqual(
            self.service.search(""),
            []
        )

    def test_search_limit(self):

        books = self.service.search(
            "Harry", limit=1
        )

        self.assertEqual(len(books), 1)

    def test_popular_books(self):

        books = self.service.popular_books(3)

        self.assertEqual(
            [b["book_id"] for b in books],
            [3, 1, 2]
        )

    def test_duplicate_book_ids(self):

        duplicate = pd.concat(
            [self.data, self.data.iloc[:1]]
        )

        with self.assertRaises(ValueError):

            BookMetadataService(duplicate)

    def test_missing_required_column(self):

        invalid = self.data.drop(
            columns=["title"]
        )

        with self.assertRaises(ValueError):

            BookMetadataService(invalid)


if __name__ == "__main__":
    unittest.main()
