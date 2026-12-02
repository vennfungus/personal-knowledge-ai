# src.backend.app.llm.openai_client

import os

from dotenv import load_dotenv
from openai import OpenAI as OpenAISDK

from app.llm.base import BaseLLMClient


load_dotenv()


class OpenAILLMClient(BaseLLMClient):

    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_MODEL")

        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY is not configured."
            )

        self.client = OpenAISDK(
            api_key=self.api_key
        )

    def generate(self, prompt: str) -> str:
        """
        Send a prompt to OpenAI and return generated text.
        """

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = self.client.responses.create(
            model=self.model,
            input=prompt
        )

        return response.output_text