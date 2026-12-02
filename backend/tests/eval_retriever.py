
import argparse
import json
import shutil
from pathlib import Path

from app.rag.ingestion import ingest_document
from app.rag.embedding import EmbeddingEngine
from app.rag.vector_store import VectorStore
from app.rag.retriever import Retriever

from app.eval.retriever_metrics import (
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_f1,
    calculate_hit_rate_at_k,
    calculate_mrr
)


def load_evaluation_questions(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation dataset must be a non-empty list.")

    for index, item in enumerate(questions):
        if not isinstance(item, dict):
            raise ValueError(f"Question at index {index} must be an object.")

        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"Question at index {index} is invalid.")

        relevant = item.get("relevant_chunks")

        if not isinstance(relevant, list):
            raise ValueError(
                f"relevant_chunks at index {index} must be a list."
            )

        if any(not isinstance(chunk, int) for chunk in relevant):
            raise ValueError(
                f"relevant_chunks at index {index} must contain integers."
            )

    return questions


def evaluate_answerable_questions(
    retriever: Retriever,
    questions: list[dict],
    top_k: int
) -> dict:

    precision_scores = []
    recall_scores = []
    hit_scores = []
    reciprocal_ranks = []

    print(f"\n--- Top-{top_k} Detailed Results ---")

    for item in questions:

        query = item["question"]
        relevant_chunks = item["relevant_chunks"]

        # Unanswerable questions are evaluated separately.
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

        hit_rate = calculate_hit_rate_at_k(
            retrieved_indices,
            relevant_chunks
        )

        reciprocal_rank = calculate_mrr(
            retrieved_indices,
            relevant_chunks
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        hit_scores.append(hit_rate)
        reciprocal_ranks.append(reciprocal_rank)

        print(f"\nQuestion: {query}")
        print(f"Relevant chunks: {relevant_chunks}")
        print(f"Retrieved chunks: {retrieved_indices}")
        print(f"Precision@{top_k}: {precision:.2%}")
        print(f"Recall@{top_k}: {recall:.2%}")
        print(f"Hit Rate@{top_k}: {hit_rate:.2%}")
        print(f"Reciprocal Rank: {reciprocal_rank:.4f}")

    if not precision_scores:
        print("No answerable questions available.")
        return {}

    avg_precision = sum(precision_scores) / len(precision_scores)
    avg_recall = sum(recall_scores) / len(recall_scores)
    avg_hit_rate = sum(hit_scores) / len(hit_scores)
    avg_mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

    avg_f1 = calculate_f1(
        avg_precision,
        avg_recall
    )

    metrics = {
        "evaluated_questions": len(precision_scores),
        "precision": avg_precision,
        "recall": avg_recall,
        "f1": avg_f1,
        "hit_rate": avg_hit_rate,
        "mrr": avg_mrr
    }

    print(f"\n=== TOP-{top_k} SUMMARY ===")
    print(f"Evaluated questions: {metrics['evaluated_questions']}")
    print(f"Precision@{top_k}: {avg_precision:.2%}")
    print(f"Recall@{top_k}: {avg_recall:.2%}")
    print(f"F1@{top_k}: {avg_f1:.2%}")
    print(f"Hit Rate@{top_k}: {avg_hit_rate:.2%}")
    print(f"MRR@{top_k}: {avg_mrr:.4f}")

    return metrics


def evaluate_unanswerable_questions(
    retriever: Retriever,
    questions: list[dict],
    top_k: int = 3
) -> None:

    unanswerable_questions = [
        item for item in questions
        if not item["relevant_chunks"]
    ]

    print("\n=== UNANSWERABLE QUESTION EVALUATION ===")

    if not unanswerable_questions:
        print("No unanswerable questions available.")
        return

    correct_abstentions = 0

    for item in unanswerable_questions:

        query = item["question"]

        results = retriever.retrieve(
            query=query,
            top_k=top_k
        )

        print(f"\nQuestion: {query}")

        if not results:
            print("PASS: No chunks retrieved.")
            correct_abstentions += 1
        else:
            print("FAIL: Chunks were retrieved for an unanswerable question.")

            for rank, result in enumerate(results, start=1):
                print(
                    f"Rank {rank} | "
                    f"Distance: {result['distance']:.4f}"
                )
                print(result["text"])

    total = len(unanswerable_questions)
    accuracy = correct_abstentions / total

    print("\n=== ABSTENTION SUMMARY ===")
    print(f"Total unanswerable questions: {total}")
    print(f"Correct abstentions: {correct_abstentions}")
    print(f"Abstention Accuracy: {accuracy:.2%}")
    
    return {
        "total_questions": total,
        "correct_abstentions": correct_abstentions,
        "abstention_accuracy": accuracy
    }


def save_baseline(
    benchmark_results: dict,
    abstention_results: dict,
    baseline_path: Path
) -> None:

    baseline = {
        "top_k": {
            str(top_k): metrics
            for top_k, metrics in benchmark_results.items()
        },
        "abstention": abstention_results
    }

    baseline_path.parent.mkdir(parents=True, exist_ok=True)

    with open(baseline_path, "w", encoding="utf-8") as file:
        json.dump(baseline, file, indent=4)

    print(f"Baseline saved to: {baseline_path}")


def load_baseline(baseline_path: Path) -> dict:

    with open(baseline_path, "r", encoding="utf-8") as file:
        return json.load(file)


def compare_with_baseline(
    benchmark_results: dict,
    baseline: dict,
    tolerance: float = 0.01
) -> None:

    print("\n=== BASELINE COMPARISON ===")

    regressions = []

    for top_k, metrics in benchmark_results.items():

        key = str(top_k)

        if key not in baseline.get("top_k", {}):
            print(f"Top-{top_k}: no baseline entry, skipping.")
            continue

        print(f"\nTop-{top_k}:")

        for metric_name, current_value in metrics.items():

            if metric_name == "evaluated_questions":
                continue

            baseline_value = (
                baseline["top_k"][key].get(metric_name, 0.0)
            )

            delta = current_value - baseline_value

            print(
                f"  {metric_name}: "
                f"current={current_value:.4f} "
                f"baseline={baseline_value:.4f} "
                f"delta={delta:+.4f}"
            )

            if delta < -tolerance:
                regressions.append(
                    f"Top-{top_k} {metric_name} regressed "
                    f"by {-delta:.4f}"
                )

    if regressions:
        print("\nREGRESSIONS DETECTED:")

        for regression in regressions:
            print(f"  - {regression}")

        raise AssertionError(
            "Retrieval regression detected against baseline."
        )

    print("\nNo regressions detected. Baseline comparison passed!")


def main():

    parser = argparse.ArgumentParser(
        description="Retrieval evaluation"
    )

    baseline_group = parser.add_mutually_exclusive_group()

    baseline_group.add_argument(
        "--save-baseline",
        action="store_true",
        help="Save current results as the fixed baseline"
    )

    baseline_group.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Compare current results against the saved baseline"
    )

    parser.add_argument(
        "--baseline-path",
        default=None,
        help="Custom baseline file path"
    )

    args = parser.parse_args()

    print("\n=== REAL RETRIEVAL EVALUATION ===\n")

    backend_dir = Path(__file__).resolve().parents[1]

    document_path = backend_dir / "data" / "sample_rag.txt"
    questions_path = backend_dir / "data" / "evaluation_questions.json"

    baseline_path = (
        Path(args.baseline_path)
        if args.baseline_path
        else backend_dir / "data" / "retrieval_baseline.json"
    )

    # 1. Load evaluation dataset
    evaluation_questions = load_evaluation_questions(questions_path)

    print(f"Loaded {len(evaluation_questions)} evaluation questions.")

    # 2. Ingest document
    chunks = ingest_document(
        file_path=document_path,
        chunk_size=80,
        overlap=15
    )

    print(f"Created {len(chunks)} chunks.")

    # 3. Validate ground-truth chunk indices
    available_indices = {
        chunk["metadata"]["chunk_index"]
        for chunk in chunks
    }

    for item in evaluation_questions:
        missing_indices = (
            set(item["relevant_chunks"]) - available_indices
        )

        if missing_indices:
            raise ValueError(
                f"Question '{item['question']}' references "
                f"non-existent chunks: {missing_indices}"
            )

    # 4. Initialize embedding engine
    embedding_engine = EmbeddingEngine()

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_engine.embed_texts(texts)

    # 5. Create isolated evaluation database
    eval_db_path = backend_dir / "chroma_eval_db"

    if eval_db_path.exists():
        shutil.rmtree(eval_db_path)

    vector_store = VectorStore(
        persist_directory=str(eval_db_path),
        collection_name="evaluation_documents"
    )

    vector_store.add_chunks(chunks, embeddings)

    print(f"Stored {vector_store.count()} chunks.")

    # 6. Initialize retriever
    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store
    )

    # 7. Evaluate multiple Top-K values
    top_k_values = [1, 2, 3]

    benchmark_results = {}

    print("\n=== ANSWERABLE QUESTION EVALUATION ===")

    for top_k in top_k_values:

        metrics = evaluate_answerable_questions(
            retriever=retriever,
            questions=evaluation_questions,
            top_k=top_k
        )

        benchmark_results[top_k] = metrics

    # 8. Evaluate unanswerable questions
    abstention_results = evaluate_unanswerable_questions(
        retriever=retriever,
        questions=evaluation_questions,
        top_k=3
    )

    # 9. Save or compare against the fixed baseline
    if args.save_baseline:
        save_baseline(
            benchmark_results=benchmark_results,
            abstention_results=abstention_results,
            baseline_path=baseline_path
        )

    if args.compare_baseline:
        baseline = load_baseline(baseline_path)

        compare_with_baseline(
            benchmark_results=benchmark_results,
            baseline=baseline
        )

    print("\n=== RETRIEVAL BENCHMARK COMPLETED ===")


if __name__ == "__main__":
    main()
