
from app.rag.ingestion import ingest_document
from app.rag.embedding import EmbeddingEngine
from app.rag.vector_store import VectorStore


def main():
    # 1. Initialize embedding engine
    embedding_engine = EmbeddingEngine()

    # 2. Initialize vector database
    vector_store = VectorStore(
        persist_directory="chroma_db",
        collection_name="personal_knowledge"
    )

    # 3. Ingest a document
    chunks = ingest_document(
        "tests/data/sample.txt",
        chunk_size=15,
        overlap=5
    )

    print(f"\nIngested chunks: {len(chunks)}")

    # 4. Generate embeddings
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_engine.embed_texts(texts)

    print(f"Generated embeddings: {len(embeddings)}")

    # 5. Store chunks and embeddings
    vector_store.add_chunks(chunks, embeddings)

    print(f"Total stored chunks: {vector_store.count()}")

    # 6. Perform semantic search
    query = "How does AI learn from information?"

    query_embedding = embedding_engine.embed_text(query)

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=3
    )

    print("\n=== SEARCH RESULTS ===")

    for i, result in enumerate(results, start=1):
        print(f"\nResult {i}")
        print(f"Text: {result['text']}")
        print(f"Metadata: {result['metadata']}")
        print(f"Distance: {result['distance']}")


if __name__ == "__main__":
    main()
