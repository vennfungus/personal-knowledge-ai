
import pytest

from app.eval.keyword_evaluator import KeywordEvaluator


def test_keyword_match_normalisation():
    evaluator = KeywordEvaluator()

    result = evaluator.evaluate(
        answer="  RAG  improves  retrieval with Vector Search. ",
        expected_keywords=[
            "rag",
            "VECTOR   SEARCH",
            "generation",
        ],
    )

    assert result == {
        "matched_keywords": ["rag", "vector search"],
        "missing_keywords": ["generation"],
        "total_keywords": 3,
        "matched_count": 2,
        "coverage": 0.6667,
    }


def test_duplicate_and_empty_keywords():
    evaluator = KeywordEvaluator()

    result = evaluator.evaluate(
        answer="Chunking splits documents.",
        expected_keywords=["Chunking", "  chunking ", "splits"],
    )

    assert result["matched_keywords"] == ["chunking", "splits"]
    assert result["total_keywords"] == 2
    assert result["coverage"] == 1.0

    empty_result = evaluator.evaluate(
        answer="Anything",
        expected_keywords=[]
    )

    assert empty_result["coverage"] is None
    assert empty_result["total_keywords"] == 0


def test_keyword_validation():
    evaluator = KeywordEvaluator()

    with pytest.raises(TypeError):
        evaluator.evaluate(123, ["rag"])

    with pytest.raises(TypeError):
        evaluator.evaluate("RAG", "rag")

    with pytest.raises(ValueError):
        evaluator.evaluate("RAG", ["   "])


def test_no_keyword_match():
    evaluator = KeywordEvaluator()

    result = evaluator.evaluate(
        answer="RAG retrieves relevant documents.",
        expected_keywords=["neural network", "deep learning"]
    )

    assert result["matched_count"] == 0
    assert result["missing_keywords"] == [
        "neural network",
        "deep learning"
    ]
    assert result["coverage"] == 0.0


def test_empty_answer():
    evaluator = KeywordEvaluator()

    result = evaluator.evaluate(
        answer="",
        expected_keywords=["rag"]
    )

    assert result["matched_count"] == 0
    assert result["coverage"] == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
