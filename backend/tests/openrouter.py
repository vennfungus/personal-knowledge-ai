
from app.llm.openrouter_client import OpenRouterLLMClient


def main():
    llm = OpenRouterLLMClient()

    prompt = """
    Explain Retrieval Augmented Generation
    in simple terms.
    """

    answer = llm.generate(prompt)

    print("\n=== OPENROUTER RESPONSE ===\n")
    print(answer)

    assert isinstance(answer, str)
    assert len(answer.strip()) > 0

    print("\nOpenRouter Client test passed!")


if __name__ == "__main__":
    main()