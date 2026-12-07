# src.backend.app.models.schemas.py

from pydantic import BaseModel, Field, field_validator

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
    
    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty or contain only whitespace.")

        return value

class SourceResponse(BaseModel):
    source_id: str
    source: str | None = None
    page_number: int | None = None
    chunk_index: int | None = None
    text: str

class CitationValidationResponse(BaseModel):
    valid_citations: list[str]
    invalid_citations: list[str]
    has_citation: bool
    is_valid: bool

class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceResponse]
    valid_citations: CitationValidationResponse
    groundedness_evaluation: dict | None = None

class IngestionResponse(BaseModel):
    filename: str
    document_id: str
    chunks_created: int
    status: str