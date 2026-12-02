# src.backend.app.rag.pipeline

from typing import Optional

from app.rag.retriever import Retriever
from app.rag.prompt_builder import PromptBuilder
from app.rag.context_filter import ContextFilter
from app.eval.citation_validator import CitationValidator
from app.eval.groundedness_evaluator import GroundednessEvaluator
from app.llm.base import BaseLLMClient

class RAGPipeline:

    def __init__(
        self,
        retriever: Retriever,
        prompt_builder: PromptBuilder,
        context_filter: ContextFilter,
        citation_validator: CitationValidator,
        llm_client: BaseLLMClient,
        enable_groundedness: bool = False,
        groundedness_evaluator: Optional[GroundednessEvaluator] = None
    ):
        self.retriever = retriever
        self.prompt_builder = prompt_builder
        self.context_filter = context_filter
        self.citation_validator = citation_validator
        self.llm_client = llm_client
        self.enable_groundedness = enable_groundedness
        self.groundedness_evaluator = groundedness_evaluator

        if self.enable_groundedness and self.groundedness_evaluator is None:
            raise ValueError(
                "groundedness_evaluator is required "
                "when enable_groundedness is True."
            )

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

        # Step 1: Retrieve relevant chunks
        retrieved_chunks = self.retriever.retrieve(
            query=query,
            top_k=top_k
        )

        # Step 2: Filter retrieved context
        filtered_chunks = self.context_filter.filter(
            retrieved_chunks
        )

        # Step 3: Handle empty context
        if not filtered_chunks:
            return {
                "question": query,
                "answer": (
                    "I could not find relevant information "
                    "in the provided documents."
                ),
                "sources": [],
                "valid_citations": {
                    "valid_citations": [],
                    "invalid_citations": [],
                    "has_citation": False,
                    "is_valid": False
                },
                "groundedness_evaluation": None
            }

        # Step 4: Build grounded prompt
        prompt = self.prompt_builder.build_prompt(
            query=query,
            retrieved_chunks=filtered_chunks
        )

        # Step 5: Generate answer
        answer = self.llm_client.generate(prompt)

        # Step 6: Extract source metadata
        sources = []

        for index, chunk in enumerate(filtered_chunks, start=1):
            metadata = chunk.get("metadata", {})

            sources.append({
                "source_id": f"S{index}",
                "source": metadata.get("source"),
                "page_number": metadata.get("page_number"),
                "chunk_index": metadata.get("chunk_index"),
                "text": chunk.get("text")
            })

        valid_source_ids = [
            source["source_id"]
            for source in sources
        ]

        citation_result = self.citation_validator.validate(
            answer=answer,
            valid_source_ids=valid_source_ids
        )

        result = {
            "question": query,
            "answer": answer,
            "sources": sources,
            "valid_citations": citation_result,
            "groundedness_evaluation": None
        }

        # Step 7: Groundedness evaluation (optional, per environment).
        # The evaluator is only injected when actually enabled,
        # so no extra LLM tokens are spent when disabled.
        if self.enable_groundedness:
            context = "\n\n".join(
                f"[{source['source_id']}]\n{source['text']}"
                for source in sources
            )

            result["groundedness_evaluation"] = (
                self.groundedness_evaluator.evaluate(
                    answer=answer,
                    context=context
                )
            )

        return result
