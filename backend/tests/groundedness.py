from app.eval.groundedness_evaluator import GroundednessEvaluator
from app.llm.openrouter_client import OpenRouterLLMClient

def test_calculate_score():

    evaluator = GroundednessEvaluator(
        llm_client=OpenRouterLLMClient()
    )

    # Test 1: 100% grounded
    claims_100 = [
        {"verdict": "supported"},
        {"verdict": "supported"}
    ]

    assert evaluator._calculate_score(claims_100) == 100.0

    # Test 2: 50% grounded
    claims_50 = [
        {"verdict": "supported"},
        {"verdict": "unsupported"}
    ]

    assert evaluator._calculate_score(claims_50) == 50.0

    # Test 3: 0% grounded
    claims_0 = [
        {"verdict": "unsupported"},
        {"verdict": "contradicted"}
    ]

    assert evaluator._calculate_score(claims_0) == 0.0

    # Test 4: Empty claims
    assert evaluator._calculate_score([]) == 0.0

    print("Groundedness score tests passed!")


def test_validate_result():

    evaluator = GroundednessEvaluator(
        llm_client=OpenRouterLLMClient()
    )

    # Valid result
    valid_result = {
        "claims": [
            {
                "claim": "Chunking splits documents.",
                "verdict": "supported",
                "reason": "The context confirms this."
            }
        ]
    }

    assert evaluator._validate_result(valid_result) == valid_result

    # Invalid verdict
    invalid_result = {
        "claims": [
            {
                "claim": "Chunking splits documents.",
                "verdict": "maybe",
                "reason": "Unknown verdict."
            }
        ]
    }

    try:
        evaluator._validate_result(invalid_result)
        assert False, "Expected ValueError"
    except ValueError:
        pass

    print("Groundedness validation tests passed!")


def test_groundedness_integration():

    llm_client = OpenRouterLLMClient()

    evaluator = GroundednessEvaluator(
        llm_client=llm_client
    )

    context = """
    Chunking is the process of splitting long documents
    into smaller segments. These segments are called chunks.

    Chunking helps improve document retrieval by allowing
    the system to search for smaller, relevant pieces of information.
    """

    answer = """
    Chunking splits long documents into smaller segments.
    These segments are called chunks.
    Chunking reduces server costs by 50%.
    """

    result = evaluator.evaluate(
        answer=answer,
        context=context
    )

    print("\nGroundedness Evaluation Result:")
    print(result)

    assert "claims" in result
    assert "groundedness_score" in result

    assert isinstance(result["claims"], list)

    assert 0 <= result["groundedness_score"] <= 100

    print("\nGroundedness integration test passed!")


if __name__ == "__main__":
    test_calculate_score()
    test_validate_result()
    test_groundedness_integration()

