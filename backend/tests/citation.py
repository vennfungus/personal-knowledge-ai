from app.eval.citation_validator import CitationValidator

def main():

    validator = CitationValidator()

    answer = """
    Chunking splits documents into smaller segments [S1].
    This improves retrieval efficiency [S1].
    It reduces server costs [S9].
    """

    valid_source_ids = ["S1", "S2"]

    result = validator.validate(
        answer=answer,
        valid_source_ids=valid_source_ids
    )

    print("\n=== CITATION VALIDATION ===\n")
    print(result)

    assert result["valid_citations"] == ["[S1]"]
    assert result["invalid_citations"] == ["[S9]"]
    assert result["has_citation"] is True
    assert result["is_valid"] is False

    print("\nCitation Validator test passed!")


if __name__ == "__main__":
    main()
