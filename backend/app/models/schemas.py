# src.backend.app.models.schemas.py

from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="The user's question",
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of chunks to retrieve",
    )
    
class SourceResponse(BaseModel):
    chunk_id: str
    source: str
    page_number: int | None = None
    distance: float


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceResponse]
    citation_valid: bool