from unittest.mock import Mock

from app.rag.pipeline import RAGPipeline
from app.rag.context_filter import ContextFilter
from app.rag.citation_validator import CitationValidator
from app.rag.groundedness_evaluator import GroundednessEvaluator

def main():

    # Mock Retriever
    retriever = Mock()

    retriever.retrieve.return_value = [
        {
            "id": "chunk_1",
            "text": "Chunking divides long documents into smaller segments.",
            "metadata": {
                "source": "sample.txt",
                "page_number": None,
                "chunk_index": 0
            },
            "distance": 0.2
        }
    ]

    # Mock PromptBuilder
    prompt_builder = Mock()

    prompt_builder.build_prompt.return_value = (
        "Answer the question using the provided context."
    )

    # Mock LLM Client
    llm_client = Mock()

    llm_client.generate.return_value = (
        "Chunking divides long documents into smaller segments. [S1]"
    )

    # Mock ContextFilter
    context_filter = Mock()

    context_filter.filter.side_effect = lambda chunks: chunks

    # Mock CitationValidator
    citation_validator = Mock()

    citation_validator.validate.return_value = {
        "valid": True,
        "invalid_citations": []
    }

    # Real evaluator with mocked LLM (groundedness disabled)
    groundedness_evaluator = GroundednessEvaluator(
        llm_client=llm_client
    )

    # Initialize Pipeline
    pipeline = RAGPipeline(
        retriever=retriever,
        prompt_builder=prompt_builder,
        context_filter=context_filter,
        citation_validator=citation_validator,
        groundedness_evaluator=groundedness_evaluator,
        llm_client=llm_client,
        enable_groundedness=False
    )

    # Run pipeline
    result = pipeline.run(
        query="What is chunking?",
        top_k=3
    )

    # Display result
    print("\n=== RAG PIPELINE RESULT ===\n")

    print("Question:", result["question"])
    print("Answer:", result["answer"])
    print("Sources:", result["sources"])

    # Assertions
    assert result["question"] == "What is chunking?"

    assert "[S1]" in result["answer"]

    assert len(result["sources"]) == 1

    assert result["sources"][0]["source"] == "sample.txt"

    assert result["groundedness_evaluation"] is None

    retriever.retrieve.assert_called_once()
    prompt_builder.build_prompt.assert_called_once()
    llm_client.generate.assert_called_once()

    print("\nRAG Pipeline test passed!")


if __name__ == "__main__":
    main()
