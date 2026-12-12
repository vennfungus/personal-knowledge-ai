
from app.rag.vector_store import VectorStore


def test_replace_document_removes_stale_chunks(tmp_path):
    vector_store = VectorStore(
        persist_directory=str(tmp_path / "test_chroma"),
        collection_name="test_documents",
    )

    # Simulate the first upload: 2 chunks.
    first_chunks = [
        {
            "id": "document_v1_0",
            "text": "First chunk",
            "metadata": {
                "document_id": "document_v1",
                "source": "sample.txt",
                "chunk_index": 0,
            },
        },
        {
            "id": "document_v1_1",
            "text": "Second chunk",
            "metadata": {
                "document_id": "document_v1",
                "source": "sample.txt",
                "chunk_index": 1,
            },
        },
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    vector_store.replace_document(first_chunks, embeddings)

    assert vector_store.count() == 2

    # Simulate uploading an updated version with only 1 chunk.
    updated_chunks = [
        {
            "id": "document_v2_0",
            "text": "Updated chunk",
            "metadata": {
                "document_id": "document_v2",
                "source": "sample.txt",
                "chunk_index": 0,
            },
        },
    ]

    vector_store.replace_document(
        updated_chunks,
        [[0.7, 0.8, 0.9]],
    )

    # Old chunks must be removed.
    assert vector_store.count() == 1

    results = vector_store.collection.get()

    assert results["ids"] == ["document_v2_0"]
    assert results["documents"] == ["Updated chunk"]
