from functools import lru_cache
from pathlib import Path

from fastapi import Depends, HTTPException

from api.dependencies.catalog import get_catalog
from src.catalog_service import CatalogService
from src.recommendation_service import RecommendationService
from src.personalized_recommendation import (
    PersonalizedRecommendationService
)


ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_research_engine(catalog):

    research = RecommendationService.from_reports(
        ROOT / "reports",
        threads=4
    )

    catalog_ids = set(
        catalog.metadata.books.index
    )

    model_ids = set(
        research.books.tolist()
    )

    if not model_ids.issubset(catalog_ids):

        raise ValueError(
            "Model catalog alignment failed"
        )

    return research


def get_research_engine(
    catalog: CatalogService = Depends(get_catalog)
):

    try:

        return load_research_engine(catalog)

    except (FileNotFoundError, ValueError) as exc:

        raise HTTPException(
            status_code=503,
            detail="Recommendation engine unavailable"
        ) from exc


@lru_cache(maxsize=1)
def get_personalized_engine(
    catalog: CatalogService = Depends(get_catalog)
):

    try:

        research = get_research_engine(catalog)

        return PersonalizedRecommendationService(
            research
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=503,
            detail="Personalized engine unavailable"
        ) from exc