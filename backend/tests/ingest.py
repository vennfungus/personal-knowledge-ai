from app.rag.ingestion import ingest_document

def test_ingest_txt():
    chunks = ingest_document(
        "tests/data/sample.txt",
        chunk_size=15,
        overlap=5
    )

    print("\n=== TXT INGESTION ===")

    for chunk in chunks:
        print(f"\nID: {chunk['id']}")
        print(f"Text: {chunk['text']}")
        print(f"Metadata: {chunk['metadata']}")

    assert len(chunks) > 0
    assert chunks[0]["metadata"]["source"] == "sample.txt"
    assert chunks[0]["metadata"]["page_number"] is None


def test_ingest_pdf():
    chunks = ingest_document(
        "tests/data/sample.pdf",
        chunk_size=15,
        overlap=5
    )

    print("\n=== PDF INGESTION ===")

    for chunk in chunks:
        print(f"\nID: {chunk['id']}")
        print(f"Text: {chunk['text']}")
        print(f"Metadata: {chunk['metadata']}")

    assert len(chunks) > 0
    assert chunks[0]["metadata"]["source"] == "sample.pdf"
    assert chunks[0]["metadata"]["page_number"] == 1

def test_ingest_generates_stable_ids():
    first_upload = ingest_document(
        "tests/data/sample.txt",
        chunk_size=15,
        overlap=5,
    )

    second_upload = ingest_document(
        "tests/data/sample.txt",
        chunk_size=15,
        overlap=5,
    )

    assert len(first_upload) == len(second_upload)

    first_ids = [chunk["id"] for chunk in first_upload]
    second_ids = [chunk["id"] for chunk in second_upload]

    assert first_ids == second_ids

    assert (
        first_upload[0]["metadata"]["content_hash"]
        == second_upload[0]["metadata"]["content_hash"]
    )


if __name__ == "__main__":
    test_ingest_txt()
    test_ingest_pdf()
    print("\nAll ingestion tests passed!")
