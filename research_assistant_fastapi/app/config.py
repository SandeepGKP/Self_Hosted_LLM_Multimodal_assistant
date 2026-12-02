"""Centralized application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for open-source inference, RAG, agents, and infra."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    app_name: str = "Open-Source Multi-Modal Research & Agentic AI Platform"
    port: int = 5000
    log_level: str = "INFO"

    # Inference Engine (Open-Source Self-Hosted Only)
    llm_backend: Literal["ollama", "litellm", "vllm"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    litellm_base_url: str = "http://localhost:4000"
    vllm_base_url: str = "http://localhost:8001/v1"
    llm_model: str = "qwen3:8b-q4_K_M"
    fallback_llm_model: str = "mistral:7b-instruct-q4_K_M"

    # Inference Tuning
    num_ctx: int = 8192
    gpu_memory_fraction: float = 0.85
    num_gpu: int = -1
    batch_size: int = 512
    temperature: float = 0.2
    max_tokens: int = 2048
    llm_timeout_seconds: float = 120.0

    # Open-Source Embeddings
    embedding_backend: Literal["ollama", "huggingface"] = "ollama"
    embedding_model: str = "bge-m3"
    embedding_dim: int = 1024

    # RAG & Vector Stores
    rag_framework: Literal["langchain", "llamaindex"] = "langchain"
    vector_store_backend: Literal["chroma", "faiss", "dual"] = "dual"
    chroma_persist_dir: str = "./data/chroma"
    chroma_host: Optional[str] = None
    chroma_port: int = 8000
    chroma_collection: str = "research_docs"
    faiss_index_dir: str = "./data/faiss"
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k_dense: int = 8
    top_k_bm25: int = 8
    top_k_final: int = 4
    reranker_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    similarity_fallback_threshold: float = 0.25

    # SearXNG Web Search
    searxng_enabled: bool = True
    searxng_url: str = "http://localhost:8080"
    searxng_max_results: int = 5
    searxng_timeout_seconds: float = 10.0

    # Database
    database_url: str = "sqlite:///./data/research_assistant.db"

    def ensure_data_dirs(self) -> None:
        """Create local persistence directories for vector stores and database."""
        Path(self.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        Path(self.faiss_index_dir).mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            db_path = self.database_url.replace("sqlite:///", "", 1)
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    settings = Settings()
    settings.ensure_data_dirs()
    return settings
