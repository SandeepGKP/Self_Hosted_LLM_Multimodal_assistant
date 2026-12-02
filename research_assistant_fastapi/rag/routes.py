"""RAG query, diagnostics, and evaluation endpoints."""

import logging
import traceback
from typing import Any, Dict, Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.monitoring import record_rag_metrics
from rag.pipeline import run_rag_pipeline
from rag.vector_store import get_vector_store

logger = logging.getLogger(__name__)
router = APIRouter()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    use_web_search: Optional[bool] = None
    framework: Optional[str] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


@router.get("/health/")
async def health():
    return {"status": "backend working"}


@router.get("/stats/")
async def rag_stats() -> Dict[str, Any]:
    """Return vector store and retrieval configuration diagnostics."""
    return get_vector_store().stats()


# Question ask endpoint (backward-compatible with frontend/src/component/ChatComponent.jsx)
@router.post("/ask/")
async def ask_question(payload: AskRequest):
    try:
        result = run_rag_pipeline(
            query=payload.question,
            use_web_search=payload.use_web_search,
            framework=payload.framework,
            top_k=payload.top_k,
        )
        record_rag_metrics(
            latency_seconds=result["metrics"]["total_ms"] / 1000.0,
            hit_count=len(result["context_used"]),
        )
        return {"answer": result}
    except Exception as e:
        logger.exception("RAG ask failed: %s", e)
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)
