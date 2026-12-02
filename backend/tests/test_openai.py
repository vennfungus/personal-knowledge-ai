from app.llm.openai_client import OpenAILLMClient


def main():
    llm_client = OpenAILLMClient()

    prompt = """
    Explain Retrieval Augmented Generation
    in simple terms.
    """

    answer = llm_client.generate(prompt)

    print("\n=== OPENAI RESPONSE ===\n")
    print(answer)

    assert isinstance(answer, str)
    assert len(answer.strip()) > 0

    print("\nOpenAI Client test passed!")


if __name__ == "__main__":
    main()
