# src.backend.app.rag.chunking

from typing import List

def chunk_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 40,
    min_last_chunk_size: int = 30
) -> List[str]:
    """
    Split text into overlapping chunks.
    Merge a small final chunk into the previous chunk.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and smaller than chunk_size"
        )

    if min_last_chunk_size < 0:
        raise ValueError("min_last_chunk_size cannot be negative")

    words = text.split()

    if not words:
        return []

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk_words = words[start:end]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

    # Merge a small final chunk into the previous chunk.
    # Merge a small final chunk into the previous chunk.
    if (
        len(chunks) > 1
        and len(chunks[-1].split()) < min_last_chunk_size
    ):
        previous_words = chunks[-2].split()
        last_words = chunks[-1].split()

        # Remove duplicated overlap before merging.
        overlap_size = 0

        max_overlap = min(
            len(previous_words),
            len(last_words)
        )

        for size in range(max_overlap, 0, -1):
            if previous_words[-size:] == last_words[:size]:
                overlap_size = size
                break

        remaining_words = last_words[overlap_size:]

        chunks[-2] += " " + " ".join(remaining_words)
        chunks.pop()

    return chunks