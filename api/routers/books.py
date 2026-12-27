from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Path

from src.catalog_service import CatalogService

from api.dependencies.catalog import get_catalog

from api.schemas.books import (
    BookResponse,
    BookPageResponse,
    CatalogFiltersResponse
)


router = APIRouter(
    prefix="/api/v1/books",
    tags=["Books"]
)


@router.get("", response_model=BookPageResponse)
def list_books(
    q: str = Query("", max_length=150),
    language: str | None = Query(None, max_length=32),
    min_rating: float | None = Query(None, ge=0, le=5),
    max_rating: float | None = Query(None, ge=0, le=5),
    year_from: int | None = None,
    year_to: int | None = None,
    sort: Literal[
        "popular",
        "rating",
        "newest",
        "oldest",
        "title"
    ] = "popular",
    page: int = Query(1, ge=1, le=1000000),
    page_size: int = Query(20, ge=1, le=100),
    catalog: CatalogService = Depends(get_catalog)
):

    try:
        return catalog.list_books(
            query=q,
            language=language,
            min_rating=min_rating,
            max_rating=max_rating,
            year_from=year_from,
            year_to=year_to,
            sort=sort,
            page=page,
            page_size=page_size
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc


@router.get(
    "/popular",
    response_model=list[BookResponse]
)
def popular_books(
    limit: int = Query(10, ge=1, le=100),
    catalog: CatalogService = Depends(get_catalog)
):
    return catalog.popular_books(limit)


@router.get(
    "/filters",
    response_model=CatalogFiltersResponse
)
def filters(
    catalog: CatalogService = Depends(get_catalog)
):
    return catalog.filters()


@router.get(
    "/{book_id}",
    response_model=BookResponse
)
def book_detail(
    book_id: int = Path(..., ge=1),
    catalog: CatalogService = Depends(get_catalog)
):

    book = catalog.get_book(book_id)

    if book is None:
        raise HTTPException(
            status_code=404,
            detail="Book not found"
        )

    return book
