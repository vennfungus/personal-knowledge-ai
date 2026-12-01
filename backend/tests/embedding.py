
from app.rag.embedding import EmbeddingEngine


def main():
    engine = EmbeddingEngine()

    sentences = [
        "Machine learning enables computers to learn from data.",
        "Artificial intelligence allows machines to perform intelligent tasks.",
        "I enjoy eating pizza and drinking coffee."
    ]

    vectors = engine.embed_texts(sentences)

    print("\n=== EMBEDDING RESULTS ===")

    for i, vector in enumerate(vectors):
        print(f"\nSentence {i + 1}: {sentences[i]}")
        print(f"Vector dimensions: {len(vector)}")
        print(f"First 5 values: {vector[:5]}")

    assert len(vectors) == 3
    assert all(len(vector) == 384 for vector in vectors)

    print("\nEmbedding test passed!")


if __name__ == "__main__":
    main()
