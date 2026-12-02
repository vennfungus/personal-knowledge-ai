from app.eval.retriever_metrics import (
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_f1
)

def main():

    retrieved_chunks = [0, 2, 3, 5, 7]
    relevant_chunks = [0, 2, 4, 6]

    k = 5

    precision = calculate_precision_at_k(
        retrieved_chunks,
        relevant_chunks,
        k
    )

    recall = calculate_recall_at_k(
        retrieved_chunks,
        relevant_chunks,
        k
    )

    f1 = calculate_f1(
        precision,
        recall
    )

    print("\n=== RETRIEVAL EVALUATION ===\n")

    print(f"Precision@{k}: {precision:.2%}")
    print(f"Recall@{k}: {recall:.2%}")
    print(f"F1@{k}: {f1:.2%}")

    assert precision == 0.4
    assert recall == 0.5

    print("\nEvaluation test passed!")


if __name__ == "__main__":
    main()