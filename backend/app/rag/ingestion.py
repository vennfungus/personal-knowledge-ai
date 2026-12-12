# src.backend.app.rag.ingestion

import hashlib
from pathlib import Path

from app.rag.chunking import chunk_text
from app.rag.document_parser import extract_text

def ingest_document(
    file_path: str | Path,
    chunk_size: int = 200,
    overlap: int = 40,
) -> list[dict]:
    """
    Extract, chunk, and attach stable metadata to a document.

    The document ID is based on the file content hash.
    Re-ingesting identical content therefore produces identical chunk IDs.
    """
    path = Path(file_path)

    # 1. Generate a deterministic document ID from file content.
    file_content = path.read_bytes()
    content_hash = hashlib.sha256(file_content).hexdigest()
    document_id = content_hash

    # 2. Extract text from PDF or TXT.
    pages = extract_text(path)

    processed_chunks = []
    chunk_index = 0

    # 3. Process each page separately.
    for page in pages:
        page_text = page["text"]
        page_number = page["page_number"]

        chunks = chunk_text(
            text=page_text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        # 4. Attach stable IDs and metadata.
        for chunk in chunks:
            processed_chunks.append({
                "id": f"{document_id}_{chunk_index}",
                "text": chunk,
                "metadata": {
                    "document_id": document_id,
                    "content_hash": content_hash,
                    "source": path.name,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                },
            })

            chunk_index += 1

    return processed_chunks