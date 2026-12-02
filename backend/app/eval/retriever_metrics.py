# src.backend.app.eval.retriever_metrics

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

def calculate_hit_rate_at_k(
    retrieved_indices: list[int],
    relevant_indices: list[int]
) -> float:
    """
    Returns 1.0 if at least one relevant chunk
    appears in the retrieved results, otherwise 0.0.
    """
    if not relevant_indices:
        return 0.0

    return float(
        bool(set(retrieved_indices) & set(relevant_indices))
    )


def calculate_mrr(
    retrieved_indices: list[int],
    relevant_indices: list[int]
) -> float:
    """
    Mean Reciprocal Rank for a single query.

    Returns the reciprocal rank of the first relevant
    retrieved chunk. Returns 0.0 if none is found.
    """
    if not relevant_indices:
        return 0.0

    relevant_set = set(relevant_indices)

    for rank, chunk_index in enumerate(retrieved_indices, start=1):
        if chunk_index in relevant_set:
            return 1.0 / rank

    return 0.0
