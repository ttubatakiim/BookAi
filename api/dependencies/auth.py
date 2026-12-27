from functools import lru_cache

from fastapi import Depends, HTTPException, Response
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from api.session_service import SessionService


bearer_scheme = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def get_session_service():
    return SessionService()


def unauthorized():
    return HTTPException(
        status_code=401,
        detail="Authentication required",
        headers={"WWW-Authenticate": "Bearer"}
    )


def get_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(
        bearer_scheme
    )
):
    if credentials is None:
        raise unauthorized()

    if credentials.scheme.lower() != "bearer":
        raise unauthorized()

    return credentials.credentials


def get_current_user(
    response: Response,
    token: str = Depends(get_token),
    sessions: SessionService = Depends(get_session_service)
):
    user = sessions.resolve(token)

    if user is None:
        raise unauthorized()

    response.headers["Cache-Control"] = "no-store"

    return user


def require_admin(
    user: dict = Depends(get_current_user)
):
    if user["role"] != "ADMIN":
        raise HTTPException(
            status_code=403,
            detail="Administrator access required"
        )

    return user


def require_reader(
    user: dict = Depends(get_current_user)
):
    if user["role"] != "USER":
        raise HTTPException(
            status_code=403,
            detail="Reader access required"
        )

    return user
