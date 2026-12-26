from pydantic import BaseModel


class BookResponse(BaseModel):

    book_id: int
    goodreads_book_id: int
    title: str
    authors: str
    average_rating: float
    ratings_count: int
    publication_year: int | None
    language: str | None
    image_url: str | None
    small_image_url: str | None
    goodreads_url: str


class BookPageResponse(BaseModel):

    items: list[BookResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


class LanguageFilter(BaseModel):

    code: str
    count: int


class CatalogFiltersResponse(BaseModel):

    catalog_size: int
    languages: list[LanguageFilter]
    unknown_language_count: int
    min_year: int | None
    max_year: int | None
    sort_options: list[str]
