import math


class CatalogService:

    SORT_OPTIONS = {
        "popular": ("ratings_count", False),
        "rating": ("average_rating", False),
        "newest": ("original_publication_year", False),
        "oldest": ("original_publication_year", True),
        "title": ("title", True)
    }

    def __init__(self, metadata):
        self.metadata = metadata

    def list_books(
        self,
        query="",
        language=None,
        min_rating=None,
        max_rating=None,
        year_from=None,
        year_to=None,
        sort="popular",
        page=1,
        page_size=20
    ):

        if page < 1 or not 1 <= page_size <= 100:
            raise ValueError("Invalid pagination")

        if sort not in self.SORT_OPTIONS:
            raise ValueError("Invalid sort option")

        if (
            min_rating is not None
            and max_rating is not None
            and min_rating > max_rating
        ):
            raise ValueError("Invalid rating range")

        if (
            year_from is not None
            and year_to is not None
            and year_from > year_to
        ):
            raise ValueError("Invalid year range")

        data = self.metadata.books.reset_index(drop=True)

        query = query.strip()

        if query:
            mask = (
                data.title.str.contains(
                    query,
                    case=False,
                    regex=False,
                    na=False
                )
                |
                data.authors.str.contains(
                    query,
                    case=False,
                    regex=False,
                    na=False
                )
            )

            data = data.loc[mask]

        if language:
            data = data.loc[
                data.language_code.str.casefold()
                == language.strip().casefold()
            ]

        if min_rating is not None:
            data = data.loc[
                data.average_rating >= min_rating
            ]

        if max_rating is not None:
            data = data.loc[
                data.average_rating <= max_rating
            ]

        if year_from is not None:
            data = data.loc[
                data.original_publication_year >= year_from
            ]

        if year_to is not None:
            data = data.loc[
                data.original_publication_year <= year_to
            ]

        column, ascending = self.SORT_OPTIONS[sort]

        if sort == "title":
            data = data.assign(
                sort_title=data.title.str.casefold()
            )
            column = "sort_title"

        data = data.sort_values(
            [column, "book_id"],
            ascending=[ascending, True],
            na_position="last"
        )

        total = len(data)

        start = (page - 1) * page_size
        end = start + page_size

        selected = data.iloc[start:end]

        return {
            "items": self.metadata.get_books(
                selected.book_id.tolist()
            ),
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": math.ceil(total / page_size)
        }

    def get_book(self, book_id):
        return self.metadata.get_book(book_id)

    def popular_books(self, limit=10):
        return self.metadata.popular_books(limit)

    def filters(self):

        data = self.metadata.books

        languages = (
            data.language_code
            .dropna()
            .value_counts()
            .sort_index()
        )

        years = (
            data.original_publication_year.dropna()
        )

        return {
            "catalog_size": len(data),
            "languages": [
                {
                    "code": str(code),
                    "count": int(count)
                }
                for code, count in languages.items()
            ],
            "unknown_language_count": int(
                data.language_code.isna().sum()
            ),
            "min_year": (
                int(years.min())
                if not years.empty else None
            ),
            "max_year": (
                int(years.max())
                if not years.empty else None
            ),
            "sort_options": list(self.SORT_OPTIONS)
        }
