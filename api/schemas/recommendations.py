from pydantic import BaseModel

from api.schemas.books import BookResponse


class RecommendedBook(BookResponse):

    rank: int


class RecommendationResponse(BaseModel):

    requested_model: str
    effective_model: str

    interaction_count: int
    positive_ratings: int
    ignored_ratings: int

    cf_weight: float | None
    als_weight: float | None

    fallback_reason: str | None
    latency_ms: float

    book_ids: list[int]
    books: list[RecommendedBook]