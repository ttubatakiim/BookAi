import json
from pathlib import Path
from typing import Literal

import pandas as pd

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, StrictBool

from api.dependencies.auth import (
    require_admin,
    get_session_service
)
from api.dependencies.catalog import get_catalog
from api.session_service import SessionService
from src.recommendation_service import MODEL_NAMES


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

DEFAULT_MODEL = "adaptive_weighted_balanced"

router = APIRouter(
    prefix="/api/v1/admin",
    tags=["Administration"],
    dependencies=[Depends(require_admin)]
)


EXPERIMENT_REPORTS = {
    "final_comparison":
        "final_verification_results.csv",
    "statistical_analysis":
        "final_statistical_analysis.csv",
    "user_groups":
        "final_statistical_groups.csv",
    "hyperparameter_optimization":
        "als_hyperparameter_results.csv",
    "verification_checks":
        "final_verification_checks.csv",
    "service_regression":
        "recommendation_service_verification.csv"
}

PERFORMANCE_REPORTS = {
    "benchmark":
        "performance_benchmark_summary.csv",
    "resources":
        "performance_benchmark_resources.csv",
    "groups":
        "performance_benchmark_groups.csv",
    "evaluation_timing":
        "final_hybrid_timing.csv"
}


class UserStatusRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    is_active: StrictBool


class DefaultModelRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    model: str


def serialize_user(row):

    result = dict(row)
    result["is_active"] = bool(result["is_active"])

    return result


def current_model(db):

    model = db.get_setting(
        "default_model",
        DEFAULT_MODEL
    )

    if model not in MODEL_NAMES:
        return DEFAULT_MODEL

    return model


def read_report(filename):

    path = REPORTS / filename

    if not path.is_file():
        return {
            "filename": filename,
            "available": False,
            "columns": [],
            "rows": []
        }

    try:

        frame = pd.read_csv(path)

        records = json.loads(
            frame.to_json(
                orient="records",
                double_precision=15
            )
        )

        return {
            "filename": filename,
            "available": True,
            "columns": frame.columns.tolist(),
            "row_count": len(frame),
            "rows": records
        }

    except (
        OSError,
        ValueError,
        pd.errors.ParserError
    ):

        return {
            "filename": filename,
            "available": False,
            "columns": [],
            "rows": [],
            "error": "Report could not be read"
        }


@router.get("/dashboard")
def dashboard(
    sessions: SessionService = Depends(
        get_session_service
    ),
    catalog=Depends(get_catalog)
):

    with sessions.db.connect() as conn:

        conn.execute("BEGIN")

        accounts = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COUNT(CASE WHEN role = 'USER'
                    THEN 1 END) AS readers,
                COUNT(CASE WHEN role = 'ADMIN'
                    THEN 1 END) AS administrators,
                COUNT(CASE WHEN is_active = 1
                    THEN 1 END) AS active,
                COUNT(CASE WHEN is_active = 0
                    THEN 1 END) AS inactive
            FROM users
            """
        ).fetchone()

        library = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COUNT(CASE WHEN is_favorite = 1
                    THEN 1 END) AS favorites,
                COUNT(CASE WHEN status = 'want_to_read'
                    THEN 1 END) AS want_to_read,
                COUNT(CASE WHEN status = 'reading'
                    THEN 1 END) AS reading,
                COUNT(CASE WHEN status = 'completed'
                    THEN 1 END) AS completed
            FROM library
            """
        ).fetchone()

        ratings = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                AVG(rating) AS average_rating
            FROM ratings
            """
        ).fetchone()

    return {
        "accounts": dict(accounts),
        "library": dict(library),
        "ratings": dict(ratings),
        "catalog_size": catalog.filters()["catalog_size"],
        "model_count": len(MODEL_NAMES),
        "default_model": current_model(sessions.db)
    }


@router.get("/users")
def list_users(
    q: str = Query(default="", max_length=100),
    role: Literal["USER", "ADMIN"] | None = None,
    active: bool | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    sessions: SessionService = Depends(
        get_session_service
    )
):

    conditions = []
    parameters = []

    if q.strip():

        conditions.append(
            """
            (
                INSTR(LOWER(username), LOWER(?)) > 0
                OR
                INSTR(LOWER(display_name), LOWER(?)) > 0
            )
            """
        )

        parameters.extend([q.strip(), q.strip()])

    if role is not None:
        conditions.append("role = ?")
        parameters.append(role)

    if active is not None:
        conditions.append("is_active = ?")
        parameters.append(int(active))

    where = (
        " WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    with sessions.db.connect() as conn:

        conn.execute("BEGIN")

        total = conn.execute(
            "SELECT COUNT(*) AS total FROM users" + where,
            parameters
        ).fetchone()["total"]

        rows = conn.execute(
            """
            SELECT
                id, username, display_name,
                role, is_active, created_at
            FROM users
            """
            + where
            + """
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            parameters + [
                page_size,
                (page - 1) * page_size
            ]
        ).fetchall()

    return {
        "items": [
            serialize_user(row)
            for row in rows
        ],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": (
            total + page_size - 1
        ) // page_size
    }


@router.patch("/users/{user_id}/status")
def update_user_status(
    user_id: int,
    payload: UserStatusRequest,
    sessions: SessionService = Depends(
        get_session_service
    )
):

    with sessions.db.connect() as conn:

        conn.execute("BEGIN IMMEDIATE")

        user = conn.execute(
            """
            SELECT id, role
            FROM users
            WHERE id = ?
            """,
            (user_id,)
        ).fetchone()

        if user is None:
            raise HTTPException(
                status_code=404,
                detail="User not found"
            )

        if user["role"] == "ADMIN":
            raise HTTPException(
                status_code=403,
                detail="Administrator status cannot be changed"
            )

        conn.execute(
            """
            UPDATE users
            SET is_active = ?
            WHERE id = ?
            """,
            (int(payload.is_active), user_id)
        )

        if not payload.is_active:

            conn.execute(
                """
                DELETE FROM api_sessions
                WHERE user_id = ?
                """,
                (user_id,)
            )

        updated = conn.execute(
            """
            SELECT
                id, username, display_name,
                role, is_active, created_at
            FROM users
            WHERE id = ?
            """,
            (user_id,)
        ).fetchone()

    return serialize_user(updated)


@router.get("/models")
def list_models(
    sessions: SessionService = Depends(
        get_session_service
    )
):

    selected = current_model(sessions.db)

    return {
        "default_model": selected,
        "model_count": len(MODEL_NAMES),
        "models": [
            {
                "id": model_id,
                "name": name,
                "is_default": model_id == selected
            }
            for model_id, name in MODEL_NAMES.items()
        ]
    }


@router.get("/settings")
def get_settings(
    sessions: SessionService = Depends(
        get_session_service
    )
):

    return {
        "default_model": current_model(sessions.db),
        "available_models": list(MODEL_NAMES)
    }


@router.put("/settings/default-model")
def update_default_model(
    payload: DefaultModelRequest,
    sessions: SessionService = Depends(
        get_session_service
    )
):

    if payload.model not in MODEL_NAMES:

        raise HTTPException(
            status_code=422,
            detail="Unknown recommendation model"
        )

    with sessions.db.connect() as conn:

        conn.execute(
            """
            INSERT INTO settings (
                key, value, updated_at
            )
            VALUES (
                'default_model',
                ?,
                CURRENT_TIMESTAMP
            )
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = CURRENT_TIMESTAMP
            """,
            (payload.model,)
        )

    return {
        "default_model": payload.model,
        "name": MODEL_NAMES[payload.model],
        "message": "Default recommendation model updated"
    }


@router.get("/experiments")
def experiments():

    return {
        "source": "recorded_research_reports",
        "reports": {
            key: read_report(filename)
            for key, filename
            in EXPERIMENT_REPORTS.items()
        }
    }


@router.get("/performance")
def performance():

    return {
        "source": "recorded_local_benchmarks",
        "reports": {
            key: read_report(filename)
            for key, filename
            in PERFORMANCE_REPORTS.items()
        }
    }