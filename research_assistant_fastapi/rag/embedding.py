"""Open-source embedding providers via self-hosted Ollama or local HuggingFace models."""

import logging
from functools import lru_cache
from typing import List

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


def _embed_via_ollama(texts: List[str], model: str, base_url: str, timeout: float) -> List[List[float]]:
    """Generate embeddings from a self-hosted Ollama server (/api/embed with /api/embeddings fallback)."""
    url_embed = f"{base_url.rstrip('/')}/api/embed"
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url_embed, json={"model": model, "input": texts})
        if resp.status_code == 200:
            data = resp.json()
            if "embeddings" in data:
                return data["embeddings"]

        # Older Ollama versions expose /api/embeddings per prompt
        url_legacy = f"{base_url.rstrip('/')}/api/embeddings"
        vectors: List[List[float]] = []
        for text in texts:
            legacy_resp = client.post(url_legacy, json={"model": model, "prompt": text})
            legacy_resp.raise_for_status()
            vectors.append(legacy_resp.json()["embedding"])
        return vectors


@lru_cache(maxsize=2)
def _load_hf_model(model_name: str):
    """Lazily load and cache a local HuggingFace SentenceTransformer model."""
    from sentence_transformers import SentenceTransformer

    logger.info("Loading local HuggingFace embedding model: %s", model_name)
    return SentenceTransformer(model_name)


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for a batch of strings using the configured open-source backend."""
    if not texts:
        return []

    settings = get_settings()
    if settings.embedding_backend == "huggingface":
        model = _load_hf_model(settings.embedding_model)
        vectors = model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    return _embed_via_ollama(
        texts=texts,
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
        timeout=settings.llm_timeout_seconds,
    )


def generate_embedding(text: str) -> List[float]:
    """Generate a single embedding vector for text."""
    return generate_embeddings([text])[0]


def get_langchain_embeddings():
    """Return a LangChain-compatible open-source embeddings instance."""
    settings = get_settings()
    if settings.embedding_backend == "huggingface":
        from langchain_community.embeddings import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=settings.embedding_model)

    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
    )


def get_llamaindex_embeddings():
    """Return a LlamaIndex-compatible open-source embeddings instance."""
    settings = get_settings()
    from llama_index.embeddings.ollama import OllamaEmbedding

    return OllamaEmbedding(
        model_name=settings.embedding_model,
        base_url=settings.ollama_base_url,
    )
