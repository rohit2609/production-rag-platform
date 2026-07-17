# Production RAG Platform

Enterprise document intelligence platform for Retrieval Augmented Generation across PDF, Word, Excel, and CSV sources. The repository is structured for senior AI engineering interviews: modular ingestion, configurable chunking, embeddings, vector persistence, hybrid retrieval, reranking, generation, memory, evaluation, monitoring, REST APIs, Streamlit UI, Docker, CI, and documentation.

## What It Demonstrates

- Independent ingestion pipelines for `.pdf`, `.docx`, `.xlsx`, and `.csv`
- Secure configuration through `./.env` with `python-dotenv`
- No hardcoded OpenAI credentials
- Cleaning, hierarchy-preserving preprocessing, and metadata extraction
- Multiple chunking strategies: fixed, recursive, sentence, paragraph, semantic, markdown, table, sliding window
- Batched embeddings with cache support
- Persistent vector index abstraction with FAISS/Chroma extension points
- Dense retrieval, metadata filtering, hybrid retrieval, Reciprocal Rank Fusion, and reranking fallback
- Production prompt templates with citations and hallucination guardrails
- Session memory, evaluation reports, monitoring reports, FastAPI, Streamlit, Docker, and CI

## Architecture

```mermaid
flowchart LR
    A[Enterprise Documents] --> B{Discovery}
    B --> C1[PDF Pipeline]
    B --> C2[DOCX Pipeline]
    B --> C3[XLSX Pipeline]
    B --> C4[CSV Pipeline]
    C1 --> D[Cleaning and Metadata]
    C2 --> D
    C3 --> D
    C4 --> D
    D --> E[Chunking Strategies]
    E --> F[Embedding Provider]
    F --> G[(Vector Store)]
    H[User Query] --> I[Dense + Sparse Retrieval]
    G --> I
    I --> J[RRF + Reranking]
    J --> K[Prompt Builder]
    K --> L[OpenAI Chat Model]
    L --> M[Answer + Citations]
    J --> N[Evaluation]
    I --> O[Monitoring]
```

## Query Sequence

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI
    participant R as Retriever
    participant V as Vector Store
    participant L as LLM
    participant M as Monitoring
    U->>API: POST /query
    API->>R: retrieve(question, filters)
    R->>V: dense search + metadata filters
    R->>R: sparse search + RRF + rerank
    R->>M: retrieval latency and hit metrics
    API->>L: grounded prompt with citations
    L-->>API: generated answer
    API->>M: tokens, latency, cost estimate
    API-->>U: answer, citations, insufficient_context flag
```

## Quickstart

```bash
cp .env.example .env
python -m pip install -r requirements.txt
pytest -q
```

For offline development without OpenAI calls:

```bash
export RAG_ALLOW_LOCAL_EMBEDDINGS=true
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

For production generation, set these in `.env`:

```bash
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

## API

- `POST /upload` uploads and indexes a document
- `POST /query` retrieves context and generates an answer
- `POST /chat` adds session memory for follow-up questions
- `POST /reindex` rebuilds the vector index from `./data/`
- `GET /documents` lists discovered enterprise documents
- `GET /health` returns service health
- `GET /metrics` returns latency, usage, cost, and retrieval metrics

If `RAG_API_KEY` is set, protected endpoints require `X-API-Key`.

## Streamlit

```bash
streamlit run src/ui/streamlit_app.py
```

The UI supports document upload, reindexing, chat, source citations, retrieved chunk inspection, scores, and conversation history.

## Configuration

Runtime settings are loaded from `.env`; defaults are documented in `.env.example` and `configs/default.yaml`. Missing OpenAI variables fail gracefully when OpenAI embeddings or generation are requested.

## Evaluation and Monitoring

The notebook and pipeline generate:

- `outputs/evaluation_report.json`
- `outputs/monitoring_report.json`
- `vector_db/index.json`

Metrics include context precision/recall proxies, retrieval precision/recall, latency, token usage, cost estimates, hit rate, and indexed chunk counts.

## Deployment

```bash
docker compose up --build
```

See `deployment/DEPLOYMENT.md` for local API, UI, and Docker notes.

## Troubleshooting

- Missing OpenAI configuration: copy `.env.example` to `.env` and set `OPENAI_API_KEY`, `OPENAI_MODEL`, and `OPENAI_EMBEDDING_MODEL`.
- DOCX fidelity: install `python-docx`; the platform also includes a stdlib XML fallback.
- Scanned PDFs: OCR is represented by a placeholder unless Tesseract and an OCR implementation are enabled.
- Empty retrieval: run `POST /reindex` or `RAG_ALLOW_LOCAL_EMBEDDINGS=true pytest -q` for offline validation.

