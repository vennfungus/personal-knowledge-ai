
from app.rag.context_filter import ContextFilter


def main():

    context_filter = ContextFilter(
        max_distance=0.7,
        max_chunks=2
    )

    mock_chunks = [
        {
            "text": "Relevant chunk A",
            "distance": 0.25
        },
        {
            "text": "Relevant chunk B",
            "distance": 0.42
        },
        {
            "text": "Weakly relevant chunk C",
            "distance": 0.65
        },
        {
            "text": "Irrelevant chunk D",
            "distance": 0.95
        }
    ]

    results = context_filter.filter(mock_chunks)

    print("\n=== CONTEXT FILTER RESULT ===")

    for chunk in results:
        print(chunk["text"])
        print(f"Distance: {chunk['distance']}")

    assert len(results) == 2
    assert results[0]["text"] == "Relevant chunk A"
    assert results[1]["text"] == "Relevant chunk B"

    print("\nContext Filter test passed!")


if __name__ == "__main__":
    main()
