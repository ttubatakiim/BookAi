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
def get_personalized_engine(
    catalog: CatalogService = Depends(get_catalog)
):

    try:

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

        return PersonalizedRecommendationService(
            research
        )

    except (FileNotFoundError, ValueError) as exc:

        raise HTTPException(
            status_code=503,
            detail="Recommendation engine unavailable"
        ) from exc