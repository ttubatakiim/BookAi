from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Response
)

from api.dependencies.auth import require_reader
from api.dependencies.library import get_library_service

from api.schemas.library import (
    ReadingStatus,
    StatusRequest,
    FavoriteRequest,
    RatingRequest,
    LibraryEntryResponse,
    RatingResponse
)

from src.library_service import LibraryService


router = APIRouter(
    prefix="/api/v1/library",
    tags=["Library"]
)


ratings_router = APIRouter(
    prefix="/api/v1/ratings",
    tags=["Ratings"]
)


@router.get(
    "",
    response_model=list[LibraryEntryResponse]
)
def list_library(
    status: ReadingStatus | None = None,
    favorites_only: bool = False,
    user: dict = Depends(require_reader),
    service: LibraryService = Depends(get_library_service)
):

    return service.list_library(
        user["id"],
        status=status,
        favorites_only=favorites_only
    )


@router.put(
    "/{book_id}/status",
    response_model=LibraryEntryResponse
)
def set_status(
    payload: StatusRequest,
    book_id: int = Path(..., ge=1),
    user: dict = Depends(require_reader),
    service: LibraryService = Depends(get_library_service)
):

    try:

        return service.set_status(
            user["id"],
            book_id,
            payload.status
        )

    except LookupError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc


@router.put(
    "/{book_id}/favorite",
    response_model=LibraryEntryResponse
)
def set_favorite(
    payload: FavoriteRequest,
    book_id: int = Path(..., ge=1),
    user: dict = Depends(require_reader),
    service: LibraryService = Depends(get_library_service)
):

    try:

        return service.set_favorite(
            user["id"],
            book_id,
            payload.is_favorite
        )

    except LookupError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc


@router.delete(
    "/{book_id}",
    status_code=204,
    response_class=Response
)
def remove_book(
    book_id: int = Path(..., ge=1),
    user: dict = Depends(require_reader),
    service: LibraryService = Depends(get_library_service)
):

    service.remove_book(
        user["id"], book_id
    )

    return Response(
        status_code=204,
        headers={"Cache-Control": "no-store"}
    )


@ratings_router.get(
    "",
    response_model=list[RatingResponse]
)
def list_ratings(
    user: dict = Depends(require_reader),
    service: LibraryService = Depends(get_library_service)
):

    return service.list_ratings(
        user["id"]
    )


@ratings_router.put(
    "/{book_id}",
    response_model=RatingResponse
)
def set_rating(
    payload: RatingRequest,
    book_id: int = Path(..., ge=1),
    user: dict = Depends(require_reader),
    service: LibraryService = Depends(get_library_service)
):

    try:

        return service.set_rating(
            user["id"],
            book_id,
            payload.rating
        )

    except LookupError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc


@ratings_router.delete(
    "/{book_id}",
    status_code=204,
    response_class=Response
)
def remove_rating(
    book_id: int = Path(..., ge=1),
    user: dict = Depends(require_reader),
    service: LibraryService = Depends(get_library_service)
):

    service.remove_rating(
        user["id"], book_id
    )

    return Response(
        status_code=204,
        headers={"Cache-Control": "no-store"}
    )
