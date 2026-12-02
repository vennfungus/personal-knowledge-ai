# src.backend.app.rag.citation_validator

import re

class CitationValidator:

    def validate(
        self,
        answer: str,
        valid_source_ids: list[str]
    ) -> dict:
        """
        Validate citation IDs in an LLM-generated answer.
        """

        if not answer or not answer.strip():
            raise ValueError("Answer cannot be empty.")

        # 1. Extract citation IDs from the answer
        citations = re.findall(
            r"\[S\d+\]",
            answer
        )

        # 2. Remove duplicate citations
        citations = list(set(citations))

        # 3. Normalize valid source IDs
        valid_citations = [
            f"[{source_id}]"
            for source_id in valid_source_ids
        ]

        # 4. Separate valid and invalid citations
        valid = [
            citation
            for citation in citations
            if citation in valid_citations
        ]

        invalid = [
            citation
            for citation in citations
            if citation not in valid_citations
        ]

        # 5. Return validation result
        return {
            "valid_citations": sorted(
                valid,
                key=lambda x: int(x[2:-1])
            ),
            "invalid_citations": sorted(
                invalid,
                key=lambda x: int(x[2:-1])
            ),
            "has_citation": len(citations) > 0,
            "is_valid": (
                len(citations) > 0
                and len(invalid) == 0
            )
        }