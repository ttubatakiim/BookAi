from fastapi import FastAPI

app = FastAPI(
    title="BookAI API",
    description="Personalized book recommendation platform",
    version="0.6.0"
)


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
