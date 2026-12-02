"""FastAPI entry point for the Open-Source Multi-Modal Research & Agentic AI Platform."""

import logging
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agents.routes import router as agents_router
from app.config import get_settings
from app.database import init_db
from app.monitoring import router as monitoring_router
from documents.routes import router as documents_router
from rag.openai_compat import router as openai_compat_router
from rag.routes import router as rag_router

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_data_dirs()
    init_db()
    yield


app = FastAPI(
    title="Multi-Modal Research Assistant (Open-Source LLM & Agentic Stack)",
    description=(
        "Self-hosted FastAPI backend for document ingestion, hybrid ChromaDB/FAISS + BM25 RAG, "
        "SearXNG search augmentation, LangGraph/Hermes/OpenClaw agentic workflows, and OpenAI-compatible serving."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers (preserving existing endpoints + adding v1 OpenAI-compat, agents, and monitoring)
app.include_router(documents_router, prefix="/api/documents", tags=["documents"])
app.include_router(rag_router, prefix="/api/rag", tags=["rag"])
app.include_router(agents_router, prefix="/api/agents", tags=["agents"])
app.include_router(openai_compat_router, prefix="/v1", tags=["openai-compatible"])
app.include_router(monitoring_router, tags=["monitoring"])


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "FastAPI backend working",
        "llm_backend": settings.llm_backend,
        "llm_model": settings.llm_model,
        "vector_store_backend": settings.vector_store_backend,
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", settings.port))
    uvicorn.run(app, host="0.0.0.0", port=port)
