from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.routers.auth import router as auth_router
from api.routers.books import router as books_router
from api.routers.library import router as library_router, ratings_router
from api.routers.recommendations import router as recommendations_router
from api.routers import admin
from api.routers import research

app = FastAPI(
    title="BookAI API",
    description="Personalized book recommendation platform",
    version="0.6.0"
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError
):
    errors = [
        {
            "loc": error["loc"],
            "msg": error["msg"],
            "type": error["type"]
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=422,
        content={"detail": errors},
        headers={"Cache-Control": "no-store"}
    )


app.include_router(auth_router)
app.include_router(books_router)
app.include_router(library_router)
app.include_router(ratings_router)
app.include_router(recommendations_router)
app.include_router(admin.router)
app.include_router(research.router)

@app.get("/", tags=["System"])
def root():
    return {
        "application": "BookAI",
        "version": "0.6.0"
    }


@app.get("/api/v1/health", tags=["System"])
def health_check():
    return {
        "status": "ok",
        "service": "bookai-api"
    }


