"""SearXNG self-hosted metasearch client for search-augmented RAG and agents."""

import logging
from dataclasses import dataclass
from typing import List, Optional

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class WebSearchResult:
    """Normalized SearXNG web result."""

    title: str
    url: str
    snippet: str
    engine: str = "searxng"


def search_searxng(
    query: str,
    max_results: Optional[int] = None,
    categories: str = "general",
) -> List[WebSearchResult]:
    """Query self-hosted SearXNG JSON API and return top web snippets."""
    settings = get_settings()
    if not settings.searxng_enabled or not query.strip():
        return []

    limit = max_results or settings.searxng_max_results
    endpoint = f"{settings.searxng_url.rstrip('/')}/search"
    params = {
        "q": query,
        "format": "json",
        "categories": categories,
    }

    try:
        with httpx.Client(timeout=settings.searxng_timeout_seconds) as client:
            response = client.get(endpoint, params=params)
            response.raise_for_status()
            payload = response.json()
    except Exception as exc:
        logger.warning("SearXNG search unavailable (%s); continuing without web results.", exc)
        return []

    results: List[WebSearchResult] = []
    for item in payload.get("results", [])[:limit]:
        results.append(
            WebSearchResult(
                title=item.get("title", "Untitled"),
                url=item.get("url", ""),
                snippet=item.get("content", "") or item.get("snippet", ""),
                engine=",".join(item.get("engines", [])) or "searxng",
            )
        )
    return results
