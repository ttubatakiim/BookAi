from typing import Literal, Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from api.schemas.books import BookResponse


ReadingStatus = Literal[
    "want_to_read",
    "reading",
    "completed"
]


class StatusRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    status: ReadingStatus


class FavoriteRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    is_favorite: StrictBool


class RatingRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    rating: Annotated[
        int,
        Field(strict=True, ge=1, le=5)
    ]


class LibraryEntryResponse(BaseModel):

    book_id: int
    status: ReadingStatus
    is_favorite: bool
    updated_at: str
    rating: int | None
    book: BookResponse | None


class RatingResponse(BaseModel):

    book_id: int
    rating: int
    updated_at: str
    book: BookResponse | None
