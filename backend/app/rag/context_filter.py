# src.backend.app.rag.context_filter

class ContextFilter:

    def __init__(
        self,
        max_distance: float = 0.8,
        max_chunks: int = 3
    ):
        if not 0 <= max_distance <= 2:
            raise ValueError("Invalid max_distance.")

        if max_chunks <= 0:
            raise ValueError("max_chunks must be positive.")

        self.max_distance = max_distance
        self.max_chunks = max_chunks

    def filter(
        self,
        retrieved_chunks: list[dict]
    ) -> list[dict]:

        filtered_chunks = [
            chunk
            for chunk in retrieved_chunks
            if chunk["distance"] <= self.max_distance
        ]

        return filtered_chunks[:self.max_chunks]