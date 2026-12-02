# src.backend.app.rag.eval

def calculate_precision_at_k(
    retrieved_chunks: list[int],
    relevant_chunks: list[int],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be greater than 0")

    retrieved = retrieved_chunks[:k]

    relevant_count = len(
        set(retrieved) & set(relevant_chunks)
    )

    return relevant_count / k


def calculate_recall_at_k(
    retrieved_chunks: list[int],
    relevant_chunks: list[int],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be greater than 0")

    if not relevant_chunks:
        return 0.0

    retrieved = set(retrieved_chunks[:k])
    relevant = set(relevant_chunks)

    relevant_count = len(retrieved & relevant)

    return relevant_count / len(relevant)

def calculate_f1(precision: float, recall: float) -> float:

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )