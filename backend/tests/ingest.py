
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


if __name__ == "__main__":
    test_ingest_txt()
    test_ingest_pdf()
    print("\nAll ingestion tests passed!")
