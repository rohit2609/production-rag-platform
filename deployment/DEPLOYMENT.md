# Deployment Guide

## Local API

```bash
cp .env.example .env
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

## Streamlit UI

```bash
streamlit run src/ui/streamlit_app.py
```

## Docker Compose

```bash
docker compose up --build
```

Use `RAG_API_KEY` in `.env` to require the `X-API-Key` header for protected endpoints.

