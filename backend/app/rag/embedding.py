#src.backend.app.rag.embedding

import os
import math

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

class EmbeddingEngine:
    """
    Generate text embeddings using Google's Gemini API.
    """
    DIMENSIONS = 768
    BATCH_SIZE = 100

    def __init__(self, model_name: str | None = None):
        self.api_key = os.getenv("GEMINI_API_KEY")

        self.model_name = model_name or os.getenv(
            "GEMINI_EMBEDDING_MODEL",
            "gemini-embedding-001",
        )

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not configured."
            )

        self.client = genai.Client(api_key=self.api_key)

    def embed_text(self, text: str) -> list[float]:
        """Embed a single query for retrieval."""

        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        return self._embed(
            [text],
            task_type="RETRIEVAL_QUERY",
        )[0]

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Embed document chunks for retrieval."""

        if not texts:
            return []

        if any(not text or not text.strip() for text in texts):
            raise ValueError(
                "Texts cannot contain empty values."
            )

        return self._embed(
            texts,
            task_type="RETRIEVAL_DOCUMENT",
        )

    def _embed(
        self,
        texts: list[str],
        task_type: str,
    ) -> list[list[float]]:
        """Call Gemini in batches and normalize vectors."""

        all_vectors = []

        try:
            for start in range(0, len(texts), self.BATCH_SIZE):
                batch = texts[
                    start:start + self.BATCH_SIZE
                ]

                response = self.client.models.embed_content(
                    model=self.model_name,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.DIMENSIONS,
                    ),
                )

                embeddings = response.embeddings or []

                if len(embeddings) != len(batch):
                    raise RuntimeError(
                        "Gemini returned an unexpected number "
                        "of embedding vectors."
                    )

                for embedding in embeddings:
                    vector = list(embedding.values)

                    if len(vector) != self.DIMENSIONS:
                        raise RuntimeError(
                            "Gemini returned an unexpected "
                            f"embedding dimension: {len(vector)}."
                        )

                    magnitude = math.sqrt(
                        sum(value * value for value in vector)
                    )

                    if magnitude == 0:
                        raise RuntimeError(
                            "Gemini returned a zero embedding vector."
                        )

                    normalized = [
                        value / magnitude
                        for value in vector
                    ]

                    all_vectors.append(normalized)

        except Exception as error:
            raise RuntimeError(
                f"Gemini embedding request failed: {error}"
            ) from error
        return all_vectors