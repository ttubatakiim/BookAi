from fastapi import APIRouter, Depends, HTTPException, Response

from api.schemas.auth import (
    RegisterRequest,
    LoginRequest,
    UserResponse,
    LoginResponse
)

from api.session_service import SessionService

from api.dependencies.auth import (
    get_session_service,
    get_current_user,
    get_token
)


router = APIRouter(
    prefix="/api/v1/auth",
    tags=["Authentication"]
)


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=201
)
def register(
    payload: RegisterRequest,
    response: Response,
    sessions: SessionService = Depends(get_session_service)
):
    try:
        user = sessions.auth.register(
            payload.username,
            payload.display_name,
            payload.password
        )

        response.headers["Cache-Control"] = "no-store"

        return user

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc


@router.post(
    "/login",
    response_model=LoginResponse
)
def login(
    payload: LoginRequest,
    response: Response,
    sessions: SessionService = Depends(get_session_service)
):
    user = sessions.auth.authenticate(
        payload.username,
        payload.password
    )

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password"
        )

    token = sessions.issue(user["id"])

    response.headers["Cache-Control"] = "no-store"

    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": sessions.ttl_seconds,
        "user": user
    }


@router.get(
    "/me",
    response_model=UserResponse
)
def me(
    user: dict = Depends(get_current_user)
):
    return user


@router.post(
    "/logout",
    status_code=204,
    response_class=Response
)
def logout(
    token: str = Depends(get_token),
    sessions: SessionService = Depends(get_session_service)
):
    sessions.revoke(token)

    return Response(
        status_code=204,
        headers={"Cache-Control": "no-store"}
    )
