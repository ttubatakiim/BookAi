from itertools import combinations

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Path
)

from api.dependencies.auth import require_admin
from api.dependencies.catalog import get_catalog
from api.dependencies.recommendations import (
    get_research_engine
)

from src.catalog_service import CatalogService

from src.recommendation_service import (
    RecommendationService,
    MODEL_NAMES
)


router = APIRouter(
    prefix="/api/v1/admin/research",
    tags=["Research Laboratory"],
    dependencies=[Depends(require_admin)]
)


def require_research_user(engine, user_id):

    profile = engine.user_profile(user_id)

    if not profile["known_user"]:

        raise HTTPException(
            status_code=404,
            detail="Research user not found"
        )

    return profile


@router.get("/summary")
def research_summary(
    engine: RecommendationService = Depends(
        get_research_engine
    )
):

    counts = engine.counts

    return {
        "dataset": "Goodbooks-10k",
        "source": "training_dataset",
        "research_users": int(len(engine.users)),
        "books": int(len(engine.books)),
        "training_interactions": int(
            engine.matrix.nnz
        ),
        "model_count": len(MODEL_NAMES),
        "latent_factors": int(engine.Q.shape[1]),
        "user_id_min": int(engine.users.min()),
        "user_id_max": int(engine.users.max()),
        "groups": {
            "cold-start": int((counts == 0).sum()),
            "1-20": int(
                ((counts > 0) & (counts <= 20)).sum()
            ),
            "21-50": int(
                ((counts > 20) & (counts <= 50)).sum()
            ),
            "51+": int((counts > 50).sum())
        },
        "models": MODEL_NAMES
    }


@router.get("/users/{user_id}")
def research_user(
    user_id: int = Path(..., ge=1),
    page: int = Query(1, ge=1, le=1000000),
    page_size: int = Query(20, ge=1, le=100),
    engine: RecommendationService = Depends(
        get_research_engine
    ),
    catalog: CatalogService = Depends(get_catalog)
):

    profile = require_research_user(
        engine,
        user_id
    )

    history = engine.user_history(user_id)

    total = len(history)

    start = (page - 1) * page_size
    end = start + page_size

    items = []

    for row in history.iloc[start:end].itertuples(
        index=False
    ):

        book_id = int(row.book_id)

        items.append({
            "book_id": book_id,
            "rating": float(row.rating),
            "book": catalog.get_book(book_id)
        })

    return {
        "profile": profile,
        "history": {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": (
                total + page_size - 1
            ) // page_size
        }
    }


@router.get("/users/{user_id}/compare")
def compare_models(
    user_id: int = Path(..., ge=1),
    limit: int = Query(10, ge=1, le=50),
    engine: RecommendationService = Depends(
        get_research_engine
    ),
    catalog: CatalogService = Depends(get_catalog)
):

    profile = require_research_user(
        engine,
        user_id
    )

    results = engine.compare_models(
        user_id,
        k=limit
    )

    model_results = []

    all_books = set()

    for result in results:

        books = []

        for rank, book_id in enumerate(
            result["book_ids"],
            start=1
        ):

            book = catalog.get_book(book_id)

            books.append({
                "rank": rank,
                "book_id": book_id,
                "book": book
            })

            all_books.add(book_id)

        model_results.append({
            **result,
            "model_name": MODEL_NAMES[
                result["requested_model"]
            ],
            "books": books
        })

    overlap = []

    for first, second in combinations(
        model_results,
        2
    ):

        a = set(first["book_ids"])
        b = set(second["book_ids"])

        intersection = a & b

        union = a | b

        overlap.append({
            "model_a": first["requested_model"],
            "model_b": second["requested_model"],
            "common_books": len(intersection),
            "union_books": len(union),
            "jaccard_similarity": (
                len(intersection) / len(union)
                if union else 0.0
            )
        })

    return {
        "profile": profile,
        "limit": limit,
        "models": model_results,
        "unique_recommended_books": len(all_books),
        "overlap": overlap,
        "timing_scope": "single_request_engine_latency",
        "data_scope": "research_training_profile"
    }