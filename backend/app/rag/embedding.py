# src.backend.app.rag.embedding

import os
import requests
from dotenv import load_dotenv

load_dotenv()

class EmbeddingEngine:
    def __init__(self, model_name: str | None = None):
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.model_name = model_name or os.getenv(
            "OPENROUTER_EMBEDDING_MODEL",
            "nvidia/nemotron-3.5-embed-1b:free",
        )

        self.api_url = "https://openrouter.ai/api/v1/embeddings"

        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is not configured."
            )

    def embed_text(self, text: str) -> list[float]:
        """Convert a single text into an embedding vector."""
        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        embeddings = self.embed_texts([text])
        return embeddings[0]

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Convert multiple texts into embedding vectors."""
        if not texts:
            return []

        if any(not text or not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty values.")

        response = requests.post(
            self.api_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "input": texts,
                "encoding_format": "float",
            },
            timeout=90,
        )

        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            raise RuntimeError(
                f"OpenRouter embedding request failed: "
                f"{response.text}"
            ) from error

        result = response.json()
        data = result.get("data", [])

        if len(data) != len(texts):
            raise RuntimeError(
                "OpenRouter returned an unexpected number "
                "of embedding vectors."
            )

        # Ensure vectors follow the original input order.
        data = sorted(data, key=lambda item: item["index"])

        vectors = [
            item["embedding"]
            for item in data
        ]

        # Normalize vectors to unit length.
        normalized_vectors = []

        for vector in vectors:
            magnitude = sum(value * value for value in vector) ** 0.5

            if magnitude == 0:
                raise RuntimeError(
                    "OpenRouter returned a zero embedding vector."
                )

            normalized_vectors.append([
                value / magnitude
                for value in vector
            ])

        return normalized_vectors