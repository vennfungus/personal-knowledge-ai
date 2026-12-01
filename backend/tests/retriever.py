
from app.rag.embedding import EmbeddingEngine
from app.rag.vector_store import VectorStore
from app.rag.retriever import Retriever


def main():
    # 1. Initialize dependencies
    embedding_engine = EmbeddingEngine()

    vector_store = VectorStore(
        persist_directory="chroma_db",
        collection_name="personal_knowledge"
    )

    # 2. Initialize Retriever
    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    # 3. Define a query
    query = "What is chunking?"

    # 4. Retrieve relevant chunks
    results = retriever.retrieve(
        query=query,
        top_k=3
    )

    # 5. Display results
    print(f"\nQuery: {query}")
    print(f"Retrieved chunks: {len(results)}")

    print("\n=== RETRIEVAL RESULTS ===")

    for i, result in enumerate(results, start=1):
        print(f"\nRank: {i}")
        print(f"Text: {result['text']}")
        print(f"Source: {result['metadata'].get('source')}")
        print(f"Page: {result['metadata'].get('page_number')}")
        print(f"Distance: {result['distance']}")

    assert len(results) > 0

    print("\nRetriever test passed!")


if __name__ == "__main__":
    main()
