"""Production open-source RAG pipeline (Hybrid ChromaDB/FAISS + BM25 + Reranker + SearXNG + Ollama)."""

import logging
import time
from typing import Any, Dict, List, Optional

from app.config import get_settings
from rag.embedding import generate_embedding
from rag.llm_client import LLMResponse, chat_completion, get_langchain_llm, get_llamaindex_llm
from rag.vector_store import RetrievedChunk, get_vector_store
from rag.web_search import WebSearchResult, search_searxng

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a precise, open-source AI research assistant. "
    "Answer ONLY using the provided Document Context and Web Search Results. "
    "Cite sources inline using [Doc: <filename> p.<page>] or [Web: <url>]. "
    "If the provided context does not contain enough information, explicitly state what is missing—never fabricate facts."
)


def fix_code_blocks(markdown_text: str) -> str:
    """Ensure fenced markdown code blocks are cleanly separated and never stripped."""
    if not markdown_text:
        return ""
    lines = markdown_text.split("\n")
    fixed_lines: List[str] = []
    in_block = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_block and idx > 0 and lines[idx - 1].strip() != "":
                fixed_lines.append("")
            in_block = not in_block
            fixed_lines.append(stripped)
            continue
        fixed_lines.append(line)
    return "\n".join(fixed_lines)


def retrieve_context(query: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
    """Retrieve and rerank relevant chunks using hybrid dense + BM25 search."""
    settings = get_settings()
    store = get_vector_store()
    if store.stats()["total_chunks"] == 0:
        return []
    query_embedding = generate_embedding(query)
    return store.hybrid_search(
        query=query,
        query_embedding=query_embedding,
        top_k=top_k or settings.top_k_final,
    )


def _format_context_block(chunks: List[RetrievedChunk], web_results: List[WebSearchResult]) -> str:
    sections: List[str] = []
    if chunks:
        doc_lines = []
        for chunk in chunks:
            meta = chunk.metadata or {}
            fname = meta.get("filename", "document")
            page = meta.get("page_number", 1)
            doc_lines.append(f"[Doc: {fname} p.{page}] (score={chunk.score:.4f})\n{chunk.text}")
        sections.append("### Document Context\n" + "\n\n".join(doc_lines))

    if web_results:
        web_lines = [
            f"[Web: {w.url}] {w.title}\n{w.snippet}"
            for w in web_results
        ]
        sections.append("### Web Search Results (SearXNG)\n" + "\n\n".join(web_lines))

    return "\n\n".join(sections)


def _generate_with_framework(
    query: str,
    context_block: str,
    framework: str,
) -> LLMResponse:
    user_prompt = f"{context_block}\n\n### Question\n{query}\n\n### Grounded Answer"

    if framework == "langchain":
        try:
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import ChatPromptTemplate

            start = time.perf_counter()
            prompt = ChatPromptTemplate.from_messages(
                [("system", _SYSTEM_PROMPT), ("human", "{user_prompt}")]
            )
            llm = get_langchain_llm()
            chain = prompt | llm | StrOutputParser()
            text = chain.invoke({"user_prompt": user_prompt})
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return LLMResponse(
                content=text.strip(),
                model=get_settings().llm_model,
                backend="langchain+ollama",
                latency_ms=round(elapsed_ms, 2),
            )
        except ImportError:
            logger.debug("langchain packages not installed; using unified Ollama HTTP client.")

    if framework == "llamaindex":
        try:
            from llama_index.core.llms import ChatMessage

            start = time.perf_counter()
            llm = get_llamaindex_llm()
            resp = llm.chat(
                [
                    ChatMessage(role="system", content=_SYSTEM_PROMPT),
                    ChatMessage(role="user", content=user_prompt),
                ]
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return LLMResponse(
                content=str(resp.message.content).strip(),
                model=get_settings().llm_model,
                backend="llamaindex+ollama",
                latency_ms=round(elapsed_ms, 2),
            )
        except ImportError:
            logger.debug("llama-index packages not installed; using unified Ollama HTTP client.")

    return chat_completion(
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    )


def generate_answer(
    query: str,
    chunks: List[RetrievedChunk],
    web_results: Optional[List[WebSearchResult]] = None,
    framework: Optional[str] = None,
) -> LLMResponse:
    """Generate a grounded, cited answer from retrieved chunks and optional SearXNG results."""
    web_results = web_results or []
    if not chunks and not web_results:
        return LLMResponse(
            content="No relevant document or web context found. Please upload a document (PDF, image, or TXT) or enable SearXNG web search.",
            model=get_settings().llm_model,
            backend="none",
            latency_ms=0.0,
        )

    settings = get_settings()
    context_block = _format_context_block(chunks, web_results)
    return _generate_with_framework(
        query=query,
        context_block=context_block,
        framework=framework or settings.rag_framework,
    )


def run_rag_pipeline(
    query: str,
    use_web_search: Optional[bool] = None,
    framework: Optional[str] = None,
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute full hybrid RAG + SearXNG fallback pipeline with latency and citation metadata."""
    start = time.perf_counter()
    settings = get_settings()

    retrieval_start = time.perf_counter()
    chunks = retrieve_context(query, top_k=top_k)
    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000.0

    should_search_web = (
        use_web_search
        if use_web_search is not None
        else (settings.searxng_enabled and (not chunks or chunks[0].score < settings.similarity_fallback_threshold))
    )
    web_results = search_searxng(query) if should_search_web else []

    llm_resp = generate_answer(query, chunks, web_results=web_results, framework=framework)
    total_ms = (time.perf_counter() - start) * 1000.0

    citations = [
        {
            "filename": (c.metadata or {}).get("filename", "document"),
            "page_number": (c.metadata or {}).get("page_number", 1),
            "score": round(c.score, 4),
            "source": c.source,
        }
        for c in chunks
    ]
    web_sources = [
        {"title": w.title, "url": w.url, "engine": w.engine}
        for w in web_results
    ]

    return {
        "answer": fix_code_blocks(llm_resp.content),
        "context_used": [c.text for c in chunks],
        "citations": citations,
        "web_sources": web_sources,
        "metrics": {
            "retrieval_ms": round(retrieval_ms, 2),
            "generation_ms": llm_resp.latency_ms,
            "total_ms": round(total_ms, 2),
            "tokens_per_sec": llm_resp.tokens_per_sec,
            "model": llm_resp.model,
            "backend": llm_resp.backend,
        },
    }
