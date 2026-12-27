from fastapi import APIRouter, Depends, Query

from api.dependencies.auth import (
    require_reader,
    get_session_service
)

from api.dependencies.catalog import get_catalog

from api.dependencies.recommendations import (
    get_personalized_engine
)

from api.schemas.recommendations import (
    RecommendationResponse
)

from api.session_service import SessionService

from src.catalog_service import CatalogService

from src.personalized_recommendation import (
    PersonalizedRecommendationService
)

from src.recommendation_service import (
    MODEL_NAMES,
    DEFAULT_MODEL
)


router = APIRouter(
    prefix="/api/v1/recommendations",
    tags=["Recommendations"]
)


@router.get(
    "",
    response_model=RecommendationResponse
)
def recommendations(
    limit: int = Query(10, ge=1, le=50),
    user: dict = Depends(require_reader),
    sessions: SessionService = Depends(get_session_service),
    catalog: CatalogService = Depends(get_catalog),
    engine: PersonalizedRecommendationService = Depends(
        get_personalized_engine
    )
):

    with sessions.db.connect() as conn:

        conn.execute("BEGIN")

        rating_rows = conn.execute("""
            SELECT book_id, rating
            FROM ratings
            WHERE user_id = ?
        """, (user["id"],)).fetchall()

        completed_rows = conn.execute("""
            SELECT book_id
            FROM library
            WHERE user_id = ?
              AND status = 'completed'
        """, (user["id"],)).fetchall()

        setting = conn.execute("""
            SELECT value
            FROM settings
            WHERE key = 'default_model'
        """).fetchone()

    ratings = {
        row["book_id"]: row["rating"]
        for row in rating_rows
    }

    completed = [
        row["book_id"]
        for row in completed_rows
    ]

    model = (
        setting["value"]
        if setting else DEFAULT_MODEL
    )

    if model not in MODEL_NAMES:
        model = DEFAULT_MODEL

    result = engine.recommend(
        ratings=ratings,
        completed_book_ids=completed,
        model=model,
        k=limit
    )

    return catalog.metadata.enrich_recommendations(
        result
    )