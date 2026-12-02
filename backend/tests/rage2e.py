import argparse
import shutil
from pathlib import Path

from app.rag.ingestion import ingest_document
from app.rag.embedding import EmbeddingEngine
from app.rag.vector_store import VectorStore
from app.rag.retriever import Retriever
from app.rag.prompt_builder import PromptBuilder
from app.rag.context_filter import ContextFilter
from app.eval.citation_validator import CitationValidator
from app.eval.groundedness_evaluator import GroundednessEvaluator
from app.rag.pipeline import RAGPipeline
from app.llm.openrouter_client import OpenRouterLLMClient


def main():

    # ==========================================
    # 1. Parse command-line arguments
    # ==========================================

    parser = argparse.ArgumentParser(
        description="End-to-End RAG Pipeline Test"
    )

    parser.add_argument(
        "--groundedness",
        choices=["on", "off"],
        default="off",
        help="Enable/disable groundedness evaluation (default: off)"
    )

    args = parser.parse_args()

    enable_groundedness = args.groundedness == "on"

    print("\n====================================")
    print("       E2E RAG PIPELINE TEST")
    print("====================================\n")

    print(
        f"Groundedness evaluation: "
        f"{'ENABLED' if enable_groundedness else 'DISABLED'}"
    )

    # ==========================================
    # 2. Locate sample document
    # ==========================================

    project_root = Path(__file__).resolve().parents[1]

    document_path = project_root / "data" / "sample_rag.txt"

    assert document_path.exists(), (
        f"Sample document not found: {document_path}"
    )

    # ==========================================
    # 3. Document ingestion
    # ==========================================

    print("\n[1] Ingesting document...")

    chunks = ingest_document(
        file_path=document_path,
        chunk_size=80,
        overlap=15
    )

    print(f"Created {len(chunks)} chunks.")

    assert len(chunks) > 0, "No chunks were generated."

    # ==========================================
    # 4. Initialize embedding engine
    # ==========================================

    print("\n[2] Initializing embedding engine...")

    embedding_engine = EmbeddingEngine()

    # ==========================================
    # 5. Generate embeddings
    # ==========================================

    print("\n[3] Generating embeddings...")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_engine.embed_texts(texts)

    assert len(embeddings) == len(chunks), (
        "Embedding count does not match chunk count."
    )

    print(f"Generated {len(embeddings)} embeddings.")
    print(f"Embedding dimension: {len(embeddings[0])}")

    # ==========================================
    # 6. Reset isolated E2E ChromaDB
    # ==========================================

    print("\n[4] Resetting E2E ChromaDB...")

    db_directory = project_root / "chroma_e2e_db"

    if db_directory.exists():
        shutil.rmtree(db_directory)

    print("ChromaDB reset complete.")

    # ==========================================
    # 7. Store chunks and embeddings
    # ==========================================

    print("\n[5] Storing chunks in ChromaDB...")

    vector_store = VectorStore(
        persist_directory=str(db_directory),
        collection_name="e2e_documents"
    )

    vector_store.add_chunks(
        chunks=chunks,
        embeddings=embeddings
    )

    stored_count = vector_store.count()

    print(f"Total stored chunks: {stored_count}")

    assert stored_count == len(chunks), (
        "Stored chunk count does not match expected count."
    )

    # ==========================================
    # 8. Initialize RAG components
    # ==========================================

    print("\n[6] Initializing RAG components...")

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    prompt_builder = PromptBuilder()

    context_filter = ContextFilter()

    citation_validator = CitationValidator()

    print("RAG components initialized.")

    # ==========================================
    # 9. Retrieval debug
    # ==========================================

    query = "What is chunking and why is it useful?"

    top_k = 3

    print("\n=== RETRIEVAL DEBUG ===\n")

    debug_matches = retriever.retrieve(
        query=query,
        top_k=top_k
    )

    for index, match in enumerate(debug_matches, start=1):

        distance = match.get("distance")

        print(
            f"[S{index}] "
            f"id={match['id']} "
            f"distance={distance:.4f}"
        )

        print("Source:", match["metadata"].get("source"))
        print("Content:", match["text"])
        print()

    assert len(debug_matches) > 0, (
        "Retriever did not return any relevant chunks."
    )

    # ==========================================
    # 10. Initialize OpenRouter LLM client
    # ==========================================

    print("\n[7] Connecting to OpenRouter...")

    llm_client = OpenRouterLLMClient()

    print("OpenRouter client initialized.")

    # ==========================================
    # 11. Initialize Groundedness Evaluator
    # ==========================================

    groundedness_evaluator = None

    if enable_groundedness:

        print("\nInitializing Groundedness Evaluator...")

        groundedness_evaluator = GroundednessEvaluator(
            llm_client=llm_client
        )

        print("Groundedness Evaluator initialized.")

    else:

        print(
            "Groundedness Evaluator skipped "
            "(evaluation disabled)."
        )

    # ==========================================
    # 12. Build RAG pipeline
    # ==========================================

    print("\n[8] Building RAG pipeline...")

    pipeline = RAGPipeline(
        retriever=retriever,
        prompt_builder=prompt_builder,
        context_filter=context_filter,
        citation_validator=citation_validator,
        llm_client=llm_client,
        enable_groundedness=enable_groundedness,
        groundedness_evaluator=groundedness_evaluator
    )

    print("RAG pipeline initialized.")

    # ==========================================
    # 13. Run RAG pipeline
    # ==========================================

    print("\n[9] Running RAG pipeline...")

    print("Question:", query)

    result = pipeline.run(
        query=query,
        top_k=top_k
    )

    # ==========================================
    # 14. Display final answer
    # ==========================================

    print("\n=== FINAL ANSWER ===\n")

    print(result["answer"])

    # ==========================================
    # 15. Display retrieved sources
    # ==========================================

    print("\n=== RETRIEVED SOURCES ===\n")

    for source in result["sources"]:

        print(f"[{source['source_id']}]")

        print("Source:", source["source"])
        print("Page:", source["page_number"])
        print("Chunk:", source["chunk_index"])
        print("Content:", source["text"])
        print()

    # ==========================================
    # 16. Display citation validation
    # ==========================================

    print("\n=== CITATION VALIDATION ===\n")

    citation_result = result["valid_citations"]

    print(citation_result)

    # ==========================================
    # 17. Display groundedness evaluation
    # ==========================================

    print("\n=== GROUNDEDNESS EVALUATION ===\n")

    evaluation = result["groundedness_evaluation"]

    if evaluation is not None:

        print(
            "Groundedness Score:",
            evaluation["groundedness_score"]
        )

        for claim in evaluation["claims"]:

            print(
                f"- [{claim['verdict']}] "
                f"{claim['claim']}"
            )

            print("  Reason:", claim["reason"])

    else:

        print(
            "Groundedness evaluation skipped."
        )

    # ==========================================
    # 18. Validate E2E results
    # ==========================================

    print("\n=== E2E ASSERTIONS ===\n")

    # Basic pipeline assertions

    assert result["question"] == query

    assert isinstance(result["answer"], str)

    assert len(result["answer"].strip()) > 0

    assert isinstance(result["sources"], list)

    assert len(result["sources"]) > 0

    # Citation validation assertions

    assert isinstance(citation_result, dict)

    assert "valid_citations" in citation_result

    assert "invalid_citations" in citation_result

    assert "has_citation" in citation_result

    assert "is_valid" in citation_result

    # Groundedness assertions

    assert "groundedness_evaluation" in result

    if enable_groundedness:

        assert evaluation is not None, (
            "Groundedness evaluation should not be None."
        )

        assert isinstance(evaluation["claims"], list)

        score = evaluation["groundedness_score"]

        assert isinstance(score, (int, float))

        assert 0 <= score <= 100

        print("Groundedness evaluation: PASSED")

    else:

        assert evaluation is None, (
            "Groundedness should be None when disabled."
        )

        print("Groundedness disabled: PASSED")

    print("Basic pipeline assertions: PASSED")
    print("Citation validation structure: PASSED")

    # ==========================================
    # 19. Final result
    # ==========================================

    print("\n====================================")
    print("       E2E RAG TEST PASSED!")
    print("====================================\n")


if __name__ == "__main__":
    main()
