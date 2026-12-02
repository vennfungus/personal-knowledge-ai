
from app.eval.retriever_metrics import (
    calculate_hit_rate_at_k,
    calculate_mrr
)


def main():
    # Case 1: Relevant chunk at rank 1
    retrieved = [2, 5, 8]
    relevant = [2]

    assert calculate_hit_rate_at_k(retrieved, relevant) == 1.0
    assert calculate_mrr(retrieved, relevant) == 1.0

    # Case 2: Relevant chunk at rank 2
    retrieved = [5, 2, 8]
    relevant = [2]

    assert calculate_hit_rate_at_k(retrieved, relevant) == 1.0
    assert calculate_mrr(retrieved, relevant) == 0.5

    # Case 3: No relevant chunk retrieved
    retrieved = [5, 6, 8]
    relevant = [2]

    assert calculate_hit_rate_at_k(retrieved, relevant) == 0.0
    assert calculate_mrr(retrieved, relevant) == 0.0

    # Case 4: Empty relevant chunks
    retrieved = [1, 2, 3]
    relevant = []

    assert calculate_hit_rate_at_k(retrieved, relevant) == 0.0
    assert calculate_mrr(retrieved, relevant) == 0.0

    print("All evaluation metric tests passed!")


if __name__ == "__main__":
    main()
