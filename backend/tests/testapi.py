import pytest

from fastapi.testclient import TestClient
from fastapi import HTTPException
from unittest.mock import Mock
from types import SimpleNamespace

from app.main import app
from app.api.dependencies import get_rag_pipeline
from app.api.routes import validate_filename

# ==========================================
# Fixtures
# ==========================================

@pytest.fixture
def mock_pipeline():
    """Create a mock RAG pipeline without real LLM or ChromaDB."""

    pipeline = Mock()

    pipeline.run.return_value = {
        "question": "What is RAG?",
        "answer": "RAG combines retrieval with generation. [S1]",
        "sources": [],
        "valid_citations": {
            "valid_citations": [],
            "invalid_citations": [],
            "has_citation": False,
            "is_valid": False,
        },
        "groundedness_evaluation": None,
    }

    pipeline.retriever = SimpleNamespace(
        embedding_engine=SimpleNamespace(
            embed_texts=Mock(return_value=[[0.1, 0.2]])
        ),
        vector_store=SimpleNamespace(
            add_chunks=Mock(),
            replace_document=Mock(),
        ),
    )

    return pipeline

@pytest.fixture
def client(mock_pipeline):
    """Create a test client with mocked RAG dependency."""

    app.dependency_overrides[get_rag_pipeline] = lambda: mock_pipeline

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()

# ==========================================
# Root and Health API Tests
# ==========================================

def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

# ==========================================
# Chat API Tests
# ==========================================

def test_chat_success(client, mock_pipeline):
    response = client.post(
        "/api/chat",
        json={
            "question": "What is RAG?",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    assert response.json()["question"] == "What is RAG?"
    assert response.json()["answer"] == "RAG combines retrieval with generation. [S1]"

    mock_pipeline.run.assert_called_once_with(
        query="What is RAG?",
        top_k=3,
    )

def test_chat_rejects_whitespace_question(client, mock_pipeline):
    response = client.post(
        "/api/chat",
        json={
            "question": "     ",
            "top_k": 3,
        },
    )

    assert response.status_code == 422
    mock_pipeline.run.assert_not_called()

def test_chat_rejects_invalid_top_k(client, mock_pipeline):
    response = client.post(
        "/api/chat",
        json={
            "question": "What is RAG?",
            "top_k": 11,
        },
    )

    assert response.status_code == 422
    mock_pipeline.run.assert_not_called()


# ==========================================
# Document Ingestion API Tests
# ==========================================

def test_ingest_success(client, mock_pipeline, monkeypatch):
    fake_chunks = [
        {
            "id": "test-document_0",
            "text": "This is a test document.",
            "metadata": {
                "document_id": "test-document",
                "source": "test.txt",
                "page_number": 1,
                "chunk_index": 0,
            },
        }
    ]

    monkeypatch.setattr(
        "app.api.routes.ingest_document",
        lambda file_path: fake_chunks,
    )

    response = client.post(
        "/api/ingest",
        files={
            "file": (
                "test.txt",
                b"This is a test document.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["filename"] == "test.txt"
    assert response.json()["document_id"] == "test-document"
    assert response.json()["chunks_created"] == 1
    assert response.json()["status"] == "success"

    mock_pipeline.retriever.embedding_engine.embed_texts.assert_called_once()
    mock_pipeline.retriever.vector_store.replace_document.assert_called_once()

def test_ingest_rejects_unsupported_file(client):
    response = client.post(
        "/api/ingest",
        files={
            "file": (
                "test.docx",
                b"Fake document content",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF and TXT files are supported."

def test_ingest_rejects_empty_document(client, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.ingest_document",
        lambda file_path: [],
    )

    response = client.post(
        "/api/ingest",
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "No extractable text found in the uploaded file."

def test_chat_handles_llm_provider_error(client, mock_pipeline):
    mock_pipeline.run.side_effect = RuntimeError(
        "OpenRouter API failed. API_KEY=super-secret-key"
    )

    response = client.post(
        "/api/chat",
        json={
            "question": "What is RAG?",
            "top_k": 3,
        },
    )

    assert response.status_code == 500

    # API must return a generic error message.
    assert response.json()["detail"] == (
        "An internal error occurred while processing your question."
    )

    # Sensitive information must not appear in the response.
    assert "super-secret-key" not in response.text
    assert "OpenRouter API failed" not in response.text

def test_ingest_rejects_file_larger_than_10mb(client, monkeypatch):
    response = client.post(
        "/api/ingest",
        files={
            "file": (
                "large.txt",
                b"A" * (10 * 1024 * 1024 + 1),
                "text/plain",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "File size exceeds the 10 MB limit."
    )

@pytest.mark.parametrize(
    "filename",
    [
        "../../secret.txt",
        "..\\..\\secret.txt",
    ],
)
def test_ingest_rejects_invalid_filename(client, filename):
    response = client.post(
        "/api/ingest",
        files={
            "file": (
                filename,
                b"Test content",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid filename."

@pytest.mark.parametrize(
    "filename",
    [
        "../../secret.txt",
        "..\\..\\secret.txt",
        "C:\\Windows\\system32\\config.txt",
        "",
        " ",
        ".",
        "..",
    ],
)

def test_validate_filename_rejects_invalid_names(filename):
    with pytest.raises(HTTPException) as exc_info:
        validate_filename(filename)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Invalid filename."


def test_validate_filename_accepts_valid_name():
    assert validate_filename("my_document.txt") == "my_document.txt"
