# src.backend.app.api.dependencies

from functools import lru_cache

from app.rag.embedding import EmbeddingEngine
from app.rag.vector_store import VectorStore
from app.rag.retriever import Retriever
from app.rag.prompt_builder import PromptBuilder
from app.rag.context_filter import ContextFilter
from app.rag.pipeline import RAGPipeline
from app.eval.citation_validator import CitationValidator
from app.llm.openrouter_client import OpenRouterLLMClient



@lru_cache
def get_rag_pipeline() -> RAGPipeline:
    """
    Initialize and return a shared RAG pipeline.

    The pipeline is cached so that the embedding model
    and ChromaDB connection are not recreated for every request.
    """

    # 1. Initialize embedding engine
    embedding_engine = EmbeddingEngine()

    # 2. Initialize persistent vector store
    vector_store = VectorStore(
        persist_directory="chroma_db",
        collection_name="documents_nemotron_3_5_embed_1b",
    )

    # 3. Initialize retriever
    retriever = Retriever(
        embedding_engine=embedding_engine,
        vector_store=vector_store,
    )

    # 4. Initialize RAG components
    prompt_builder = PromptBuilder()

    context_filter = ContextFilter(
        max_distance=0.75,
        max_chunks=3,
    )

    citation_validator = CitationValidator()

    # 5. Initialize LLM client
    llm_client = OpenRouterLLMClient()

    # 6. Build RAG pipeline
    pipeline = RAGPipeline(
        retriever=retriever,
        prompt_builder=prompt_builder,
        context_filter=context_filter,
        citation_validator=citation_validator,
        llm_client=llm_client,
    )

    return pipeline
