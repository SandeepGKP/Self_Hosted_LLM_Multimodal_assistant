"""Pytest fixtures providing isolated temp persistence dirs for tests."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

# Ensure test collection never connects to a live external Postgres DB from .env
_COLLECTION_TMP = Path(tempfile.mkdtemp(prefix="rag_pytest_"))
os.environ["DATABASE_URL"] = f"sqlite:///{_COLLECTION_TMP / 'collection.db'}"
os.environ["CHROMA_PERSIST_DIR"] = str(_COLLECTION_TMP / "chroma")
os.environ["FAISS_INDEX_DIR"] = str(_COLLECTION_TMP / "faiss")
os.environ["VECTOR_STORE_BACKEND"] = "faiss"
os.environ["RERANKER_ENABLED"] = "false"
os.environ["SEARXNG_ENABLED"] = "false"


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Point ChromaDB, FAISS, and SQLite to an isolated temp directory per test."""
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("FAISS_INDEX_DIR", str(tmp_path / "faiss"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "faiss")
    monkeypatch.setenv("RERANKER_ENABLED", "false")
    monkeypatch.setenv("SEARXNG_ENABLED", "false")

    from app.config import get_settings
    import rag.vector_store as vs

    get_settings.cache_clear()
    vs._store_instance = None
    yield
    get_settings.cache_clear()
    vs._store_instance = None
