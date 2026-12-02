import shutil
from pathlib import Path
from unittest import result

from app.rag.ingestion import ingest_document
from app.rag.embedding import EmbeddingEngine
from app.rag.vector_store import VectorStore
from app.rag.retriever import Retriever
from app.rag.prompt_builder import PromptBuilder
from app.rag.context_filter import ContextFilter
from app.rag.citation_validator import CitationValidator
from app.rag.groundedness_evaluator import GroundednessEvaluator
from app.rag.pipeline import RAGPipeline
from app.llm.openrouter_client import OpenRouterLLMClient

def main():

    print("\n=== E2E RAG TEST ===\n")

    # 1. Locate sample document
    project_root = Path(__file__).resolve().parents[1]
    document_path = project_root / "data" / "sample_rag.txt"

    # 2. Ingestion
    print("[1] Ingesting document...")

    chunks = ingest_document(
        file_path=document_path,
        chunk_size=80,
        overlap=15
    )

    print(f"Created {len(chunks)} chunks.")

    assert len(chunks) > 0

    # 3. Initialize embedding engine
    print("\n[2] Initializing embedding engine...")

    embedding_engine = EmbeddingEngine()

    # 4. Generate embeddings
    print("\n[3] Generating embeddings...")

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_engine.embed_texts(texts)

    assert len(embeddings) == len(chunks)

    print(f"Generated {len(embeddings)} embeddings.")
    print(f"Embedding dimension: {len(embeddings[0])}")

    # 5. Reset test vector database (clean state for every run)
    print("\n[4] Resetting ChromaDB...")

    db_directory = project_root / "chroma_e2e_db"

    if db_directory.exists():
        shutil.rmtree(db_directory)

    print("ChromaDB reset complete.")

    # 6. Store embeddings in ChromaDB
    print("\n[5] Storing chunks in ChromaDB...")

    vector_store = VectorStore(
        persist_directory=str(db_directory),
        collection_name="e2e_documents"
    )

    vector_store.add_chunks(chunks, embeddings)

    stored_count = vector_store.count()

    print(f"Total stored chunks: {stored_count}")

    assert stored_count == len(chunks)

    # 7. Initialize Retriever
    print("\n[6] Initializing Retriever...")

    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    # 8. Initialize Prompt Builder
    prompt_builder = PromptBuilder()

    # 8.1 Retrieval Debug
    query = "What is chunking and why is it useful?"
    top_k = 3

    print("\n=== RETRIEVAL DEBUG ===\n")

    debug_matches = retriever.retrieve(query=query, top_k=top_k)

    for index, match in enumerate(debug_matches, start=1):
        print(f"[S{index}] id={match['id']} distance={match.get('distance'):.4f}")
        print("Source:", match["metadata"].get("source"))
        print("Content:", match["text"])
        print()

    # 9. Build complete RAG pipeline

    # 10. Initialize real LLM client
    print("\n[7] Connecting to OpenRouter...")

    llm_client = OpenRouterLLMClient()

    # 9. Build complete RAG pipeline
    context_filter = ContextFilter()
    citation_validator = CitationValidator()

    import os

    enable_groundedness = os.getenv(
        "ENABLE_GROUNDEDNESS",
        "false"
    ).lower() in {"1", "true", "yes"}

    if enable_groundedness:
        print("Groundedness evaluation: ENABLED")

    groundedness_evaluator = GroundednessEvaluator(
        llm_client=llm_client
    )

    pipeline = RAGPipeline(
        retriever=retriever,
        prompt_builder=prompt_builder,
        context_filter=context_filter,
        citation_validator=citation_validator,
        groundedness_evaluator=groundedness_evaluator,
        llm_client=llm_client,
        enable_groundedness=enable_groundedness
    )

    # 11. Run pipeline with the debugged query
    print("\n[8] Running RAG pipeline...")
    print("Question:", query)

    result = pipeline.run(
        query=query,
        top_k=3
    )

    # 11. Display answer
    print("\n=== FINAL ANSWER ===\n")
    print(result["answer"])

    # 13. Display sources
    print("\n=== RETRIEVED SOURCES ===\n")

    for source in result["sources"]:
        print(f"[{source['source_id']}]")
        print("Source:", source["source"])
        print("Chunk:", source["chunk_index"])
        print("Content:", source["text"])
        print()

    print("\n=== CITATION VALIDATION ===\n")
    print(result["valid_citations"])
    print()

    if result["groundedness_evaluation"] is not None:
        print("=== GROUNDEDNESS EVALUATION ===\n")
        print("Score:", result["groundedness_evaluation"]["groundedness_score"])

        for claim in result["groundedness_evaluation"]["claims"]:
            print(f"- [{claim['verdict']}] {claim['claim']}")
            print(f"  Reason: {claim['reason']}")

        print()
    else:
        print("Groundedness evaluation: disabled (ENABLE_GROUNDEDNESS not set)\n")

    # 14. Basic assertions
    assert result["question"] == query
    assert isinstance(result["answer"], str)
    assert len(result["answer"].strip()) > 0
    assert len(result["sources"]) > 0
    assert "groundedness_evaluation" in result

    print("E2E RAG test passed!")


if __name__ == "__main__":
    main()