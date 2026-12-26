from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException

from src.book_metadata import BookMetadataService
from src.catalog_service import CatalogService


ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def get_catalog():

    try:
        metadata = BookMetadataService.from_csv(
            ROOT / "data/raw/books.csv"
        )

    except (FileNotFoundError, ValueError) as exc:

        raise HTTPException(
            status_code=503,
            detail="Book catalog is unavailable"
        ) from exc

    return CatalogService(metadata)
