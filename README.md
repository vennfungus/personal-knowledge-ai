# Personal Knowledge AI

An AI-powered personal knowledge assistant built with **Retrieval-Augmented Generation (RAG)**.

Upload your PDF or TXT documents and ask questions about their content. The system retrieves relevant document chunks, generates grounded answers using an LLM, and provides source references.

## Features

- PDF and TXT document ingestion
- Text chunking with configurable overlap
- Semantic search using Sentence Transformers
- Vector storage with ChromaDB (local development)
- Context filtering and retrieval
- LLM-powered answer generation via OpenRouter
- Source references and citation validation
- FastAPI backend
- Next.js chat interface
- RAG evaluation metrics and benchmark tests

## Architecture

```text
User
 |
 v
Next.js Frontend
 |
 v
FastAPI Backend
 |
 +----> Document Ingestion
 |       |
 |       v
 |    Embedding Engine
 |       |
 |       v
 |    Vector Database
 |
 +----> Retriever
         |
         v
      Context Filter
         |
         v
      Prompt Builder
         |
         v
      OpenRouter LLM
         |
         v
      Answer + Sources
```

## Tech Stack

**Frontend**
- Next.js
- React
- TypeScript
- Tailwind CSS

**Backend**
- Python
- FastAPI
- Sentence Transformers
- ChromaDB
- OpenRouter API

## Project Structure

```text
personal-knowledge-ai/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── eval/
│   │   ├── llm/
│   │   └── rag/
│   ├── tests/
│   └── .env.example
├── frontend/
│   ├── src/
│   └── .env.example
├── docs/
├── requirements.txt
└── README.md
```

## Local Development

### 1. Clone the repository

```bash
git clone https://github.com/vennfungus/personal-knowledge-ai.git
cd personal-knowledge-ai
```

### 2. Backend setup

Create and activate a Python virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure environment variables:

```bash
copy backend\.env.example backend\.env
```

Add your OpenRouter API key to `backend/.env`.

Start the backend:

```powershell
cd backend
uvicorn app.main:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

### 3. Frontend setup

Open another terminal:

```powershell
cd frontend
npm install
copy .env.example .env.local
npm run dev
```

Open:

`http://localhost:3000`

## Environment Variables

### Backend

| Variable | Description |
|---|---|
| `OPENROUTER_API_KEY` | OpenRouter API key |
| `OPENROUTER_MODEL` | LLM model identifier |
| `FRONTEND_ORIGINS` | Comma-separated allowed frontend origins |

### Frontend

| Variable | Description |
|---|---|
| `NEXT_PUBLIC_API_BASE_URL` | Backend API base URL |

Never commit real API keys or `.env` files.

## Evaluation

The project includes a RAG evaluation module for measuring retrieval quality and answer quality.

Evaluation metrics include:

- Precision@K
- Recall@K
- F1@K
- Hit Rate@K
- Mean Reciprocal Rank (MRR)
- Answer quality evaluation
- Abstention behavior

See `backend/RAG_EVALUATION.md` for details.

## Current Status

- [x] RAG baseline implementation
- [x] RAG evaluation and optimisation
- [x] FastAPI backend
- [x] Next.js frontend
- [ ] Cloud vector database integration
- [ ] Backend deployment
- [ ] Frontend deployment

## Future Improvements

- Cloud vector database support
- Production deployment
- Improved document management
- More robust citation and groundedness evaluation

## License

This project is currently developed as a personal portfolio project.
