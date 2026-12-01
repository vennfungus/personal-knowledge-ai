
from app.rag.prompt_builder import PromptBuilder


def main():
    # 1. Initialize Prompt Builder
    prompt_builder = PromptBuilder()

    # 2. Mock retrieved chunks
    retrieved_chunks = [
        {
            "text": "Chunking divides long documents into smaller segments.",
            "metadata": {
                "source": "sample.txt",
                "page_number": None,
                "chunk_index": 0
            }
        },
        {
            "text": "Embedding converts text into numerical vectors.",
            "metadata": {
                "source": "research.pdf",
                "page_number": 3,
                "chunk_index": 2
            }
        }
    ]

    # 3. Define user query
    query = "What is chunking?"

    # 4. Build prompt
    prompt = prompt_builder.build_prompt(
        query=query,
        retrieved_chunks=retrieved_chunks
    )

    # 5. Display prompt
    print("\n=== GENERATED RAG PROMPT ===\n")
    print(prompt)

    # 6. Basic validation
    assert "[S1]" in prompt
    assert "[S2]" in prompt
    assert "sample.txt" in prompt
    assert "research.pdf" in prompt
    assert "Page: 3" in prompt
    assert query in prompt

    print("\nPrompt Builder test passed!")


if __name__ == "__main__":
    main()
