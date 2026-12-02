# src.backend.app.rag.pipeline

from app.rag.retriever import Retriever
from app.rag.prompt_builder import PromptBuilder
from app.llm.base import BaseLLMClient


class RAGPipeline:

    def __init__(
        self,
        retriever: Retriever,
        prompt_builder: PromptBuilder,
        llm_client: BaseLLMClient
    ):
        self.retriever = retriever
        self.prompt_builder = prompt_builder
        self.llm_client = llm_client

    def run(
        self,
        query: str,
        top_k: int = 5
    ) -> dict:
        """
        Execute the complete RAG pipeline.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        # Step 1: Retrieve relevant document chunks
        retrieved_chunks = self.retriever.retrieve(
            query=query,
            top_k=top_k
        )

        if not retrieved_chunks:
            return {
                "question": query,
                "answer": (
                    "I could not find relevant information "
                    "in the provided documents."
                ),
                "sources": []
            }

        # Step 2: Build grounded prompt
        prompt = self.prompt_builder.build_prompt(
            query=query,
            retrieved_chunks=retrieved_chunks
        )

        # Step 3: Generate answer using LLM
        answer = self.llm_client.generate(prompt)

        # Step 4: Extract source metadata
        sources = []

        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})

            sources.append({
                "source": metadata.get("source"),
                "page_number": metadata.get("page_number"),
                "chunk_index": metadata.get("chunk_index"),
                "text": chunk.get("text")
            })

        return {
            "question": query,
            "answer": answer,
            "sources": sources
        }
