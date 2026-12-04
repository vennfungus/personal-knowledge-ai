import pytest

from app.eval.keyword_evaluator import KeywordEvaluator


@pytest.fixture
def evaluator():
    return KeywordEvaluator()


# --- Basic coverage ---


def test_full_coverage(evaluator):

    result = evaluator.evaluate(
        answer="Chunking splits documents into smaller chunks.",
        expected_keywords=["chunking", "chunks"]
    )

    assert result["coverage"] == 1.0
    assert result["matched_count"] == 2
    assert result["total_keywords"] == 2
    assert result["missing_keywords"] == []


def test_partial_coverage(evaluator):

    result = evaluator.evaluate(
        answer="Chunking splits documents.",
        expected_keywords=["chunking", "chromadb", "embedding"]
    )

    assert result["coverage"] == pytest.approx(1 / 3, abs=1e-4)
    assert result["matched_keywords"] == ["chunking"]
    assert result["missing_keywords"] == ["chromadb", "embedding"]
    assert result["matched_count"] == 1
    assert result["total_keywords"] == 3


def test_zero_coverage(evaluator):

    result = evaluator.evaluate(
        answer="Nothing related here.",
        expected_keywords=["chunking", "chromadb"]
    )

    assert result["coverage"] == 0.0
    assert result["matched_keywords"] == []
    assert result["missing_keywords"] == ["chunking", "chromadb"]


def test_empty_keywords(evaluator):

    result = evaluator.evaluate(
        answer="Any answer.",
        expected_keywords=[]
    )

    assert result["coverage"] is None
    assert result["total_keywords"] == 0
    assert result["matched_keywords"] == []


# --- Normalization ---


def test_case_insensitive_matching(evaluator):

    result = evaluator.evaluate(
        answer="CHUNKING and ChromaDB are important.",
        expected_keywords=["chunking", "chromadb"]
    )

    assert result["coverage"] == 1.0


def test_whitespace_insensitive_matching(evaluator):

    result = evaluator.evaluate(
        answer="The  vector   database is fast.",
        expected_keywords=["vector    database"]
    )

    assert result["coverage"] == 1.0


def test_duplicate_keywords_deduplicated(evaluator):

    result = evaluator.evaluate(
        answer="Chunking is useful.",
        expected_keywords=["chunking", "chunking", "Chunking"]
    )

    assert result["total_keywords"] == 1
    assert result["coverage"] == 1.0


def test_substring_matching(evaluator):

    # Keyword is matched as a substring of the answer
    result = evaluator.evaluate(
        answer="Chunking simplifies retrieval.",
        expected_keywords=["chunk"]
    )

    assert result["coverage"] == 1.0


# --- Input validation ---


def test_answer_must_be_string(evaluator):

    with pytest.raises(TypeError):
        evaluator.evaluate(
            answer=123,
            expected_keywords=["chunking"]
        )


def test_keywords_must_be_list(evaluator):

    with pytest.raises(TypeError):
        evaluator.evaluate(
            answer="Answer",
            expected_keywords="chunking"
        )


def test_keyword_must_be_string(evaluator):

    with pytest.raises(TypeError):
        evaluator.evaluate(
            answer="Answer",
            expected_keywords=[42]
        )


def test_keyword_cannot_be_empty(evaluator):

    with pytest.raises(ValueError):
        evaluator.evaluate(
            answer="Answer",
            expected_keywords=["chunking", "   "]
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
