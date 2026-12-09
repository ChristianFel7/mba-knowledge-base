from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from src.rag import RAGService


from src.pipeline import KnowledgeBasePipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="MBA Knowledge Base",
    description="Busca semântica local em PDFs e transcrições do MBA.",
    version="0.1.0",
)


class IngestRequest(BaseModel):
    force: bool = False
    prune: bool = False


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=25)
    discipline: str | None = None
    source_type: Literal["pdf", "transcript"] | None = None

class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=6, ge=1, le=20)
    discipline: str | None = None
    source_type: Literal["pdf", "transcript"] | None = None
    think: bool = False
    auto_route: bool = True

def get_pipeline() -> KnowledgeBasePipeline:
    return KnowledgeBasePipeline.from_settings()


@app.get("/", include_in_schema=False)
def read_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, object]:
    status_data = get_pipeline().status()
    qdrant_ok = bool(status_data["qdrant"].get("ok"))
    embedder_ok = bool(status_data["embedder"].get("ok"))
    return {
        "ok": qdrant_ok and embedder_ok,
        "qdrant": status_data["qdrant"],
        "embedder": status_data["embedder"],
    }


@app.get("/api/status")
def api_status() -> dict[str, object]:
    return get_pipeline().status()


@app.post("/api/ingest")
def api_ingest(payload: IngestRequest | None = None) -> dict[str, object]:
    req = payload or IngestRequest()
    report = get_pipeline().ingest(force=req.force, prune=req.prune)
    return report.to_dict()


@app.post("/api/search")
def api_search(payload: SearchRequest) -> dict[str, object]:
    try:
        results = get_pipeline().search(
            query=payload.query,
            top_k=payload.top_k,
            discipline=payload.discipline,
            source_type=payload.source_type,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Falha na busca: {exc}") from exc

    return {
        "query": payload.query,
        "count": len(results),
        "results": [item.to_dict() for item in results],
    }

@app.post("/api/ask")
def api_ask(payload: AskRequest) -> dict[str, object]:
    try:
        result = RAGService.from_settings().ask(
            question=payload.query,
            top_k=payload.top_k,
            discipline=payload.discipline,
            source_type=payload.source_type,
            think=payload.think,
            auto_route=payload.auto_route,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Falha no RAG: {exc}") from exc
    return result.to_dict()