from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.rag.context_filter import ContextFilter
    from app.rag.retriever import Retriever


def diagnose_chunk_flow(
    retriever: Retriever,
    context_filter: ContextFilter,
    query: str,
    top_k: int,
    retriever_max_distance: float = 0.8
) -> dict:
    """Report which distance threshold removes each retrieved chunk."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    query_embedding = retriever.embedding_engine.embed_text(query.strip())
    raw_chunks = retriever.vector_store.search(
        query_embedding=query_embedding,
        top_k=top_k
    )

    retriever_kept = [
        chunk
        for chunk in raw_chunks
        if chunk["distance"] <= retriever_max_distance
    ]
    retriever_removed = [
        chunk
        for chunk in raw_chunks
        if chunk["distance"] > retriever_max_distance
    ]

    context_distance_kept = [
        chunk
        for chunk in retriever_kept
        if chunk["distance"] <= context_filter.max_distance
    ]
    context_filter_removed = [
        chunk
        for chunk in retriever_kept
        if chunk["distance"] > context_filter.max_distance
    ]
    retained = context_filter.filter(retriever_kept)
    limited_by_max_chunks = context_distance_kept[context_filter.max_chunks:]

    def describe(chunks: list[dict]) -> list[dict]:
        return [
            {
                "id": chunk.get("id"),
                "distance": chunk["distance"],
                "source": chunk.get("metadata", {}).get("source"),
                "chunk_index": chunk.get("metadata", {}).get("chunk_index")
            }
            for chunk in chunks
        ]

    return {
        "query": query,
        "thresholds": {
            "retriever_max_distance": retriever_max_distance,
            "context_filter_max_distance": context_filter.max_distance,
            "context_filter_max_chunks": context_filter.max_chunks
        },
        "raw_candidate_count": len(raw_chunks),
        "retriever_removed": describe(retriever_removed),
        "context_filter_removed": describe(context_filter_removed),
        "limited_by_max_chunks": describe(limited_by_max_chunks),
        "retained_after_both": describe(retained)
    }


def print_chunk_flow_diagnostic(diagnostic: dict) -> None:
    print("\n=== CHUNK FILTER DIAGNOSTIC (QUESTION 1) ===")
    print(f"Query: {diagnostic['query']}")
    print(f"Raw candidates: {diagnostic['raw_candidate_count']}")
    print(
        f"Retriever removed "
        f"({len(diagnostic['retriever_removed'])}, distance > "
        f"{diagnostic['thresholds']['retriever_max_distance']}): "
        f"{diagnostic['retriever_removed']}"
    )
    print(
        f"Context filter removed "
        f"({len(diagnostic['context_filter_removed'])}, distance > "
        f"{diagnostic['thresholds']['context_filter_max_distance']}): "
        f"{diagnostic['context_filter_removed']}"
    )
    print(
        f"Context filter limited by max_chunks="
        f"{diagnostic['thresholds']['context_filter_max_chunks']}: "
        f"{diagnostic['limited_by_max_chunks']}"
    )
    print(
        f"Retained after both stages "
        f"({len(diagnostic['retained_after_both'])}): "
        f"{diagnostic['retained_after_both']}\n"
    )
