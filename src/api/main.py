from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.config import ConfigurationError, Settings
from src.llm import RAGGenerator
from src.memory import ConversationMemory
from src.monitoring import MetricsRegistry
from src.retrieval import RAGPipeline


app = FastAPI(title="Production RAG Platform", version="1.0.0")
metrics = MetricsRegistry()
memory = ConversationMemory()


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None
    filters: dict[str, object] | None = None
    stream: bool = False


class ChatRequest(QueryRequest):
    session_id: str = "default"


def get_settings() -> Settings:
    try:
        return Settings.from_env(validate_openai=False)
    except ConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def verify_api_key(settings: Settings = Depends(get_settings), x_api_key: str | None = Header(None)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.get("/health")
def health(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    return {"status": "ok", "vector_store": settings.vector_store}


@app.get("/metrics")
def get_metrics(_: None = Depends(verify_api_key)) -> dict[str, object]:
    return metrics.snapshot()


@app.get("/documents")
def documents(settings: Settings = Depends(get_settings), _: None = Depends(verify_api_key)) -> list[dict[str, object]]:
    return RAGPipeline(settings, metrics=metrics).discover()


@app.post("/upload")
def upload(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    _: None = Depends(verify_api_key),
) -> dict[str, object]:
    extension = Path(file.filename or "").suffix.lower()
    if extension not in {".pdf", ".docx", ".xlsx", ".csv"}:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {extension}")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    destination = settings.data_dir / f"{uuid4().hex}_{Path(file.filename or 'upload').name}"
    with destination.open("wb") as handle:
        shutil.copyfileobj(file.file, handle)
    if destination.stat().st_size > settings.upload_max_mb * 1024 * 1024:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=413, detail="Upload exceeds configured size limit")
    pipeline = RAGPipeline(settings, metrics=metrics)
    chunks = pipeline.ingest_path(destination)
    pipeline.vector_store.save()
    return {"document": destination.name, "chunks": len(chunks)}


@app.post("/reindex")
def reindex(settings: Settings = Depends(get_settings), _: None = Depends(verify_api_key)) -> dict[str, object]:
    count = RAGPipeline(settings, metrics=metrics).index_data_dir()
    metrics.save(settings.output_dir / "monitoring_report.json")
    return {"documents_indexed": count}


@app.post("/query", response_model=None)
def query(
    request: QueryRequest,
    settings: Settings = Depends(get_settings),
    _: None = Depends(verify_api_key),
):
    pipeline = RAGPipeline(settings, metrics=metrics)
    results = pipeline.retrieve(request.question, request.top_k, request.filters)
    generator = RAGGenerator(settings, metrics)
    if request.stream:
        return StreamingResponse(generator.stream(request.question, results), media_type="text/plain")
    answer = generator.generate(request.question, results)
    return {"answer": answer.answer, "citations": answer.citations, "insufficient_context": answer.insufficient_context}


@app.post("/chat")
def chat(
    request: ChatRequest,
    settings: Settings = Depends(get_settings),
    _: None = Depends(verify_api_key),
) -> dict[str, object]:
    pipeline = RAGPipeline(settings, metrics=metrics)
    question = f"{memory.compressed_context(request.session_id)}\nuser: {request.question}".strip()
    results = pipeline.retrieve(question, request.top_k, request.filters)
    answer = RAGGenerator(settings, metrics).generate(request.question, results)
    memory.append(request.session_id, "user", request.question)
    memory.append(request.session_id, "assistant", answer.answer)
    return {
        "session_id": request.session_id,
        "answer": answer.answer,
        "citations": answer.citations,
        "history": [message.__dict__ for message in memory.history(request.session_id)],
    }
