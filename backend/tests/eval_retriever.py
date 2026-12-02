import json
import shutil
from pathlib import Path

from app.rag.ingestion import ingest_document
from app.rag.embedding import EmbeddingEngine
from app.rag.vector_store import VectorStore
from app.rag.retriever import Retriever

from app.rag.eval import (
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_f1
)


def main():

    print("\n=== REAL RETRIEVAL EVALUATION ===\n")

    # 1. Locate project files
    backend_dir = Path(__file__).resolve().parents[1]

    document_path = backend_dir / "data" / "sample_rag.txt"
    questions_path = backend_dir / "data" / "evaluation_questions.json"

    # 2. Load evaluation questions
    with open(questions_path, "r", encoding="utf-8") as file:
        evaluation_questions = json.load(file)

    print(f"Loaded {len(evaluation_questions)} evaluation questions.")

    # 3. Ingest document
    chunks = ingest_document(
        file_path=document_path,
        chunk_size=80,
        overlap=15
    )

    print(f"Created {len(chunks)} chunks.")
    print("\n=== GENERATED CHUNKS ===")

    for chunk in chunks:
        print(f"\nChunk index: {chunk['metadata']['chunk_index']}")
        print(chunk["text"])

    # 4. Initialize embedding engine
    embedding_engine = EmbeddingEngine()

    # 5. Generate embeddings
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_engine.embed_texts(texts)

    # 6. Create isolated temporary vector database
    eval_db_path = backend_dir / "chroma_eval_db"

    if eval_db_path.exists():
        shutil.rmtree(eval_db_path)
    vector_store = VectorStore(
        persist_directory=str(backend_dir / "chroma_eval_db"),
        collection_name="evaluation_documents"
    )

    vector_store.add_chunks(chunks, embeddings)

    print(f"Stored {vector_store.count()} chunks.")

    # 7. Initialize Retriever
    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    # 8. Benchmark multiple Top-K values

    top_k_values = [1, 2, 3]

    print("\n=== TOP-K BENCHMARK ===")

    for top_k in top_k_values:

        precision_scores = []
        recall_scores = []

        print(f"\n--- Top-{top_k} ---")

        for item in evaluation_questions:

            query = item["question"]
            relevant_chunks = item["relevant_chunks"]

            # Skip unanswerable questions
            if not relevant_chunks:
                continue

            results = retriever.retrieve(
                query=query,
                top_k=top_k
            )

            retrieved_indices = [
                result["metadata"]["chunk_index"]
                for result in results
            ]

            precision = calculate_precision_at_k(
                retrieved_indices,
                relevant_chunks,
                top_k
            )

            recall = calculate_recall_at_k(
                retrieved_indices,
                relevant_chunks,
                top_k
            )

            precision_scores.append(precision)
            recall_scores.append(recall)

        if precision_scores: # Avoid divide by zero
            avg_precision = sum(precision_scores) / len(precision_scores)
            avg_recall = sum(recall_scores) / len(recall_scores)

            avg_f1 = calculate_f1(
                avg_precision,
                avg_recall
            )

            print(f"Evaluated questions: {len(precision_scores)}")
            print(f"Precision@{top_k}: {avg_precision:.2%}")
            print(f"Recall@{top_k}: {avg_recall:.2%}")
            print(f"F1@{top_k}: {avg_f1:.2%}")

        else:
            print("No answerable questions available for evaluation.")

    print("\n=== UNANSWERABLE QUESTION TEST ===")

    for item in evaluation_questions:

        if item["relevant_chunks"]:
            continue

        query = item["question"]

        results = retriever.retrieve(
            query=query,
            top_k=3
        )

        print(f"\nQuestion: {query}")

        if not results:
            print("No relevant chunks retrieved.")
            continue

        for rank, result in enumerate(results, start=1):
            print(
                f"Rank {rank} | "
                f"Distance: {result['distance']:.4f}"
            )
            print(result["text"])

    print("\nReal Retrieval Evaluation completed!")


if __name__ == "__main__":
    main()