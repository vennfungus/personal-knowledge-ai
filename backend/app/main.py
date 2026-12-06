
from fastapi import FastAPI

app = FastAPI(
    title="Personal Knowledge AI",
    description="A personal Retrieval-Augmented Generation application",
    version="0.1.0",
)

# Create endpoint GET at / 
@app.get("/")

# Executing while user accessing endpoint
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
