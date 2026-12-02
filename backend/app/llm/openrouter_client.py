# src.backend.app.llm.openrouter_client

import os

from dotenv import load_dotenv
from openai import OpenAI

from app.llm.base import BaseLLMClient


load_dotenv()


class OpenRouterLLMClient(BaseLLMClient):

    def __init__(self):
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.model = os.getenv(
            "OPENROUTER_MODEL",
            "openai/gpt-4.1"
        )

        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is not configured."
            )

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key
        )

    def generate(self, prompt: str) -> str:

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = self.client.chat.completions.create(
            model=self.model,

            # Model fallback chain
            extra_body={
                "models": [
                    "google/gemini-2.5-flash",
                    "deepseek/deepseek-chat"
                ],

                # Provider-level routing
                "provider": {
                    "allow_fallbacks": True
                }
            },

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response.choices[0].message.content or ""