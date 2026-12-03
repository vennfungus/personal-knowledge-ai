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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
