"""Agentic tools for hybrid document retrieval, SearXNG web search, and citation verification."""

from typing import Any, Dict, List

from app.database import SessionLocal, init_db
from documents.models import Document
from eval.evaluate_rag import _groundedness_score
from rag.pipeline import retrieve_context
from rag.web_search import search_searxng


def tool_search_documents(query: str, top_k: int = 4) -> List[Dict[str, Any]]:
    """Tool: Retrieve top reranked chunks from ChromaDB/FAISS + BM25."""
    chunks = retrieve_context(query, top_k=top_k)
    return [
        {
            "text": c.text,
            "filename": (c.metadata or {}).get("filename", "document"),
            "page_number": (c.metadata or {}).get("page_number", 1),
            "score": round(c.score, 4),
            "source": c.source,
        }
        for c in chunks
    ]


def tool_search_web(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Tool: Search live web via self-hosted SearXNG metasearch."""
    results = search_searxng(query, max_results=max_results)
    return [
        {
            "title": r.title,
            "url": r.url,
            "snippet": r.snippet,
            "engine": r.engine,
        }
        for r in results
    ]


def tool_list_documents() -> List[Dict[str, Any]]:
    """Tool: List documents currently ingested into the SQL metadata registry."""
    init_db()
    db = SessionLocal()
    try:
        docs = db.query(Document).order_by(Document.uploaded_at.desc()).all()
        return [
            {"id": d.id, "title": d.title, "file_type": d.file_type, "total_chunks": d.total_chunks}
            for d in docs
        ]
    finally:
        db.close()


def tool_verify_groundedness(answer: str, evidence_texts: List[str]) -> Dict[str, Any]:
    """Tool: Compute lexical groundedness ratio against retrieved evidence."""
    score = _groundedness_score(answer, evidence_texts)
    return {
        "groundedness_score": round(score, 4),
        "is_well_grounded": score >= 0.35 or not evidence_texts,
    }
