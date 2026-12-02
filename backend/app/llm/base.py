# src.backend.app.llm.base

from abc import ABC, abstractmethod


class BaseLLMClient(ABC):

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """
        Generate a response from an LLM.
        """
        pass