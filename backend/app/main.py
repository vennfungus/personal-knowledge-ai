# src.backend.app.main

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router


def get_allowed_origins() -> list[str]:
    """
    Read allowed frontend origins from environment variables.

    Multiple origins can be separated by commas.
    Falls back to localhost for local development.
    """
    origins = os.getenv("FRONTEND_ORIGINS", "")

    if not origins.strip():
        return [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]

    return [
        origin.strip().rstrip("/")
        for origin in origins.split(",")
        if origin.strip()
    ]


app = FastAPI(
    title="Personal Knowledge AI",
    description="A personal Retrieval-Augmented Generation application",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

app.include_router(router)


@app.get("/")
def root():
    return {
        "message": "Personal Knowledge AI API is running!",
        "status": "healthy",
    }


@app.get("/health")
def health_check():
    return {
        "service": "Personal Knowledge AI",
        "status": "healthy",
    }
