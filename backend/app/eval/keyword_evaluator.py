# src.backend.app.eval.keyword_evaluator

class KeywordEvaluator:
    """
    Evaluate an answer by checking whether it contains
    the expected keywords.
    """

    def evaluate(
        self,
        answer: str,
        expected_keywords: list[str]
    ) -> dict:

        if not isinstance(answer, str):
            raise TypeError("answer must be a string.")

        if not isinstance(expected_keywords, list):
            raise TypeError("expected_keywords must be a list.")

        for keyword in expected_keywords:
            if not isinstance(keyword, str):
                raise TypeError("Every expected keyword must be a string.")

            if not keyword.strip():
                raise ValueError("Expected keywords cannot be empty.")

        # Normalize whitespace and casing
        normalized_answer = " ".join(answer.casefold().split())

        # Remove duplicate keywords while preserving order
        keywords = list(dict.fromkeys(
            " ".join(keyword.casefold().split())
            for keyword in expected_keywords
        ))

        if not keywords:
            return {
                "matched_keywords": [],
                "missing_keywords": [],
                "total_keywords": 0,
                "matched_count": 0,
                "coverage": None
            }

        matched = [
            keyword
            for keyword in keywords
            if keyword in normalized_answer
        ]

        missing = [
            keyword
            for keyword in keywords
            if keyword not in matched
        ]

        coverage = len(matched) / len(keywords)

        return {
            "matched_keywords": matched,
            "missing_keywords": missing,
            "total_keywords": len(keywords),
            "matched_count": len(matched),
            "coverage": round(coverage, 4)
        }
