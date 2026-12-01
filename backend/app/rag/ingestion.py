# src.backend.app.rag.ingestion

from pathlib import Path
from uuid import uuid4

from app.rag.chunking import chunk_text
from app.rag.document_parser import extract_text


def ingest_document(
    file_path: str | Path,
    chunk_size: int = 200,
    overlap: int = 40
) -> list[dict]:
    """
    Extract, chunk, and attach metadata to a document.

    Returns a list of processed chunks.
    """
    path = Path(file_path)

    # 1. Generate an ID for this ingestion
    document_id = str(uuid4())

    # 2. Extract text from PDF or TXT
    pages = extract_text(path)

    processed_chunks = []
    chunk_index = 0

    # 3. Process each page separately
    for page in pages:
        page_text = page["text"]
        page_number = page["page_number"]

        # 4. Split page text into chunks
        chunks = chunk_text(
            text=page_text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        # 5. Attach metadata to every chunk
        for chunk in chunks:
            processed_chunks.append({
                "id": f"{document_id}_{chunk_index}",
                "text": chunk,
                "metadata": {
                    "document_id": document_id,
                    "source": path.name,
                    "page_number": page_number,
                    "chunk_index": chunk_index
                }
            })

            chunk_index += 1

    return processed_chunks