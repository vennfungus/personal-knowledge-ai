import pytest

from app.eval.answer_quality_evaluator import AnswerQualityEvaluator


def test_all_dimensions():
    evaluator = AnswerQualityEvaluator()

    result = evaluator.evaluate(
        keyword_result={"coverage": 0.8},
        groundedness_result={"score": 90.0},
        citation_result={"is_valid": True}
    )

    assert result == {
        "overall_score": 90.0,
        "dimensions": {
            "keyword_coverage": 80.0,
            "groundedness": 90.0,
            "citation_validity": 100.0
        },
        "evaluated_dimensions": 3
    }


def test_missing_dimensions():
    evaluator = AnswerQualityEvaluator()

    result = evaluator.evaluate(
        keyword_result={"coverage": 0.8}
    )

    assert result["overall_score"] == 80.0
    assert result["evaluated_dimensions"] == 1


def test_no_evaluation_results():
    evaluator = AnswerQualityEvaluator()

    result = evaluator.evaluate()

    assert result["overall_score"] is None
    assert result["dimensions"] == {}
    assert result["evaluated_dimensions"] == 0


def test_invalid_keyword_coverage():
    evaluator = AnswerQualityEvaluator()

    with pytest.raises(ValueError):
        evaluator.evaluate(
            keyword_result={"coverage": 1.5}
        )


def test_invalid_groundedness_score():
    evaluator = AnswerQualityEvaluator()

    with pytest.raises(ValueError):
        evaluator.evaluate(
            groundedness_result={"score": 120}
        )


def test_invalid_citation_result():
    evaluator = AnswerQualityEvaluator()

    with pytest.raises(ValueError):
        evaluator.evaluate(
            citation_result={"is_valid": "yes"}
        )


def test_non_numeric_keyword_coverage():
    evaluator = AnswerQualityEvaluator()

    with pytest.raises(TypeError):
        evaluator.evaluate(
            keyword_result={"coverage": "80%"}
        )


def test_non_numeric_groundedness_score():
    evaluator = AnswerQualityEvaluator()

    with pytest.raises(TypeError):
        evaluator.evaluate(
            groundedness_result={"score": "high"}
        )


def test_null_coverage_is_ignored():
    # KeywordEvaluator returns coverage=None for empty keywords;
    # that dimension must be skipped, not crash.
    evaluator = AnswerQualityEvaluator()

    result = evaluator.evaluate(
        keyword_result={"coverage": None},
        groundedness_result={"score": 75.0}
    )

    assert result["dimensions"] == {"groundedness": 75.0}
    assert result["overall_score"] == 75.0
    assert result["evaluated_dimensions"] == 1


def test_scores_are_rounded():
    evaluator = AnswerQualityEvaluator()

    result = evaluator.evaluate(
        keyword_result={"coverage": 1 / 3},
        groundedness_result={"score": 66.666666}
    )

    assert result["dimensions"]["keyword_coverage"] == 33.33
    assert result["dimensions"]["groundedness"] == 66.67

    expected_overall = round((33.33 + 66.67) / 2, 2)

    assert result["overall_score"] == expected_overall


def test_keyword_coverage_boundary_values():
    evaluator = AnswerQualityEvaluator()

    low = evaluator.evaluate(
        keyword_result={"coverage": 0}
    )

    high = evaluator.evaluate(
        keyword_result={"coverage": 1}
    )

    assert low["dimensions"]["keyword_coverage"] == 0.0
    assert high["dimensions"]["keyword_coverage"] == 100.0


def test_groundedness_boundary_values():
    evaluator = AnswerQualityEvaluator()

    low = evaluator.evaluate(
        groundedness_result={"score": 0}
    )

    high = evaluator.evaluate(
        groundedness_result={"score": 100}
    )

    assert low["dimensions"]["groundedness"] == 0.0
    assert high["dimensions"]["groundedness"] == 100.0


def test_citation_invalid_scores_zero():
    evaluator = AnswerQualityEvaluator()

    result = evaluator.evaluate(
        citation_result={"is_valid": False}
    )

    assert result["dimensions"]["citation_validity"] == 0.0
    assert result["overall_score"] == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
