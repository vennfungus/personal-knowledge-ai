# src.backend.app.eval.answer_quality_evaluator

class AnswerQualityEvaluator:
    """
    Aggregate individual evaluation results into
    an overall answer quality report.

    All component evaluators run independently.
    This class only aggregates their results.
    """

    def evaluate(
        self,
        keyword_result: dict | None = None,
        groundedness_result: dict | None = None,
        citation_result: dict | None = None
    ) -> dict:

        dimensions = {}

        # 1. Keyword coverage
        if keyword_result is not None:
            coverage = keyword_result.get("coverage")

            if coverage is not None:
                if not isinstance(coverage, (int, float)):
                    raise TypeError(
                        "Keyword coverage must be numeric."
                    )

                if not 0 <= coverage <= 1:
                    raise ValueError(
                        "Keyword coverage must be between 0 and 1."
                    )

                dimensions["keyword_coverage"] = round(
                    coverage * 100, 2
                )

        # 2. Groundedness score
        if groundedness_result is not None:
            score = groundedness_result.get("score")

            if score is not None:
                if not isinstance(score, (int, float)):
                    raise TypeError(
                        "Groundedness score must be numeric."
                    )

                if not 0 <= score <= 100:
                    raise ValueError(
                        "Groundedness score must be between 0 and 100."
                    )

                dimensions["groundedness"] = round(score, 2)

        # 3. Citation validity
        if citation_result is not None:
            is_valid = citation_result.get("is_valid")

            if not isinstance(is_valid, bool):
                raise ValueError(
                    "Citation result must contain a boolean is_valid."
                )

            dimensions["citation_validity"] = (
                100.0 if is_valid else 0.0
            )

        # 4. Calculate overall score
        if dimensions:
            overall_score = round(
                sum(dimensions.values()) / len(dimensions),
                2
            )
        else:
            overall_score = None

        return {
            "overall_score": overall_score,
            "dimensions": dimensions,
            "evaluated_dimensions": len(dimensions)
        }
