import unittest
from types import SimpleNamespace

from app.rag.chunk_flow_diagnostic import diagnose_chunk_flow
from app.rag.context_filter import ContextFilter


class ChunkFlowDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"id": "kept", "distance": 0.7, "metadata": {"chunk_index": 0}},
            {"id": "context-drop", "distance": 0.75, "metadata": {"chunk_index": 1}},
            {"id": "context-boundary", "distance": 0.8, "metadata": {"chunk_index": 2}},
            {"id": "retriever-drop", "distance": 0.81, "metadata": {"chunk_index": 3}},
        ]
        retriever = SimpleNamespace(
            embedding_engine=SimpleNamespace(
                embed_text=lambda query: [query]
            ),
            vector_store=SimpleNamespace(
                search=lambda query_embedding, top_k: self.chunks[:top_k]
            )
        )
        self.retriever = retriever

    def test_reports_chunks_removed_by_each_distance_threshold(self):
        report = diagnose_chunk_flow(
            retriever=self.retriever,
            context_filter=ContextFilter(max_distance=0.7),
            query="What is chunking?",
            top_k=4
        )

        self.assertEqual(report["raw_candidate_count"], 4)
        self.assertEqual(
            [chunk["id"] for chunk in report["retriever_removed"]],
            ["retriever-drop"]
        )
        self.assertEqual(
            [chunk["id"] for chunk in report["context_filter_removed"]],
            ["context-drop", "context-boundary"]
        )
        self.assertEqual(
            [chunk["id"] for chunk in report["retained_after_both"]],
            ["kept"]
        )

    def test_reports_context_filter_chunk_limit_separately(self):
        self.chunks = [
            {"id": "first", "distance": 0.1, "metadata": {}},
            {"id": "second", "distance": 0.2, "metadata": {}},
            {"id": "third", "distance": 0.3, "metadata": {}},
        ]

        report = diagnose_chunk_flow(
            retriever=self.retriever,
            context_filter=ContextFilter(max_distance=0.7, max_chunks=2),
            query="What is chunking?",
            top_k=3
        )

        self.assertEqual(report["context_filter_removed"], [])
        self.assertEqual(
            [chunk["id"] for chunk in report["limited_by_max_chunks"]],
            ["third"]
        )
        self.assertEqual(
            [chunk["id"] for chunk in report["retained_after_both"]],
            ["first", "second"]
        )

    def test_rejects_invalid_query_and_top_k(self):
        context_filter = ContextFilter()

        with self.assertRaisesRegex(ValueError, "Query cannot be empty"):
            diagnose_chunk_flow(self.retriever, context_filter, "  ", 3)

        with self.assertRaisesRegex(ValueError, "top_k must be greater than 0"):
            diagnose_chunk_flow(self.retriever, context_filter, "query", 0)


if __name__ == "__main__":
    unittest.main()
