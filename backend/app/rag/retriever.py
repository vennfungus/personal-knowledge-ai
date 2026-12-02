# src.backend.app.rag.retriever

from app.rag.embedding import EmbeddingEngine
from app.rag.vector_store import VectorStore


class Retriever:
    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        vector_store: VectorStore
    ):
        self.embedding_engine = embedding_engine
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        max_distance: float = 0.8
    ) -> list[dict]:
        """
        Retrieve the most relevant document chunks
        for a given user query.
        """

        # 1. Validate query
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        # 2. Convert query into an embedding vector
        query_embedding = self.embedding_engine.embed_text(
            query.strip()
        )

        # 3. Search similar vectors in ChromaDB
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k
        )
        results = [
            result
            for result in results
            if result["distance"] <= max_distance # filter out results that are too far away
        ]

        # 4. Return retrieved chunks
        return results