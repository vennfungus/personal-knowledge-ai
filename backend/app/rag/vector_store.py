# src.backend.app.rag.vector_store

import chromadb
from pathlib import Path

class VectorStore:
    def __init__(
        self,
        persist_directory: str = "chroma_db",
        collection_name: str = "documents"
    ):
        # Create a persistent ChromaDB client
        Path(persist_directory).mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        # Create or load an existing collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]]
    ) -> None:
        """
        Store document chunks and their embeddings.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks must match number of embeddings."
            )

        if not chunks:
            return

        ids = [chunk["id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]

        # ChromaDB does not accept None as a metadata value.
        metadatas = [
            {
                key: value
                for key, value in chunk["metadata"].items()
                if value is not None
            }
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def replace_document(
        self,
        chunks: list[dict],
        embeddings: list[list[float]]
    ) -> None:
        """
        Upsert a document's chunks and remove stale chunks
        belonging to the same source filename.
        """
        if not chunks:
            return

        source = chunks[0]["metadata"]["source"]

        # Ensure all chunks belong to the same document.
        if any(
            chunk["metadata"]["source"] != source
            for chunk in chunks
        ):
            raise ValueError(
                "All chunks must belong to the same source document."
            )

        # 1. Upsert the latest chunks first.
        self.add_chunks(chunks, embeddings)

        # 2. Find all stored chunks belonging to this filename.
        existing = self.collection.get(
            where={"source": source}
        )

        # 3. Remove outdated chunks.
        current_ids = {chunk["id"] for chunk in chunks}

        stale_ids = [
            chunk_id
            for chunk_id in existing["ids"]
            if chunk_id not in current_ids
        ]

        if stale_ids:
            self.collection.delete(ids=stale_ids)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5
    ) -> list[dict]:
        """
        Search for the most similar document chunks.
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        matches = []

        for i in range(len(results["ids"][0])):
            matches.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return matches

    def count(self) -> int:
        """
        Return the number of stored chunks.
        """
        return self.collection.count()