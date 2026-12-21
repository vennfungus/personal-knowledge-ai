# src.backend.app.api.routes

import logging
import tempfile
import re

from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File

from app.api.dependencies import get_rag_pipeline
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    IngestionResponse,
)
from app.rag.pipeline import RAGPipeline
from app.rag.ingestion import ingest_document

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
UPLOAD_READ_CHUNK_SIZE = 1024 * 1024

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api",
    tags=["Chat"],
)


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
):
    try:
        return pipeline.run(
            query=request.question,
            top_k=request.top_k,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )
    except Exception:
        logger.exception("Chat request failed")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing your question.",
        )

@router.post(
    "/ingest",
    response_model=IngestionResponse,
    tags=["Documents"],
)
def ingest(
    file: UploadFile = File(...),
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
):
    filename = validate_filename(file.filename)

    if Path(filename).suffix.lower() not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported.",
        )

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / filename

            with temp_path.open("wb") as temp_file:
                total_size = 0

                while True:
                    chunk = file.file.read(UPLOAD_READ_CHUNK_SIZE)

                    if not chunk:
                        break

                    total_size += len(chunk)

                    if total_size > MAX_UPLOAD_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="File size exceeds the 10 MB limit.",
                        )

                    temp_file.write(chunk)

            chunks = ingest_document(temp_path)

            if not chunks:
                raise HTTPException(
                    status_code=422,
                    detail="No extractable text found in the uploaded file.",
                )

            texts = [chunk["text"] for chunk in chunks]

            embeddings = pipeline.retriever.embedding_engine.embed_texts(
                texts
            )

            pipeline.retriever.vector_store.replace_document(
                chunks,
                embeddings,
            )

            return IngestionResponse(
                filename=filename,
                document_id=chunks[0]["metadata"]["document_id"],
                chunks_created=len(chunks),
                status="success",
            )

    except HTTPException:
        raise
    except Exception as error:
        logger.exception(
            "Document ingestion failed for file: %s",
            filename
        )
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while ingesting the document."
        ) from error

def validate_filename(filename: str | None) -> str:
    raw_filename = filename or ""

    if (
        not raw_filename.strip()
        or raw_filename in {".", ".."}
        or "/" in raw_filename
        or "\\" in raw_filename
        or not re.fullmatch(r"[a-zA-Z0-9._ -]+", raw_filename)
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    return raw_filename