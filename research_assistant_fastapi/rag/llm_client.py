"""Unified self-hosted open-source LLM client (Ollama, LiteLLM, vLLM) with latency telemetry."""

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Structured completion output with performance telemetry."""

    content: str
    model: str
    backend: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_sec: float = 0.0


def chat_completion(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> LLMResponse:
    """Execute chat completion against self-hosted Ollama, LiteLLM, or vLLM."""
    settings = get_settings()
    target_model = model or settings.llm_model
    temp = settings.temperature if temperature is None else temperature
    tokens = max_tokens or settings.max_tokens
    start = time.perf_counter()

    if settings.llm_backend == "ollama":
        url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
        payload: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "think": False,  # SPEED: disable qwen3 hidden reasoning (big CPU saving)
            "options": {
                "temperature": temp,
                "num_predict": tokens,
                "num_ctx": settings.num_ctx,
                "num_gpu": settings.num_gpu,
                "num_batch": settings.batch_size,
            },
        }
        with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        content = data.get("message", {}).get("content", "").strip()
        prompt_toks = int(data.get("prompt_eval_count", 0))
        comp_toks = int(data.get("eval_count", 0))
        eval_ns = data.get("eval_duration", 0) or 0
        tps = (comp_toks / (eval_ns / 1e9)) if eval_ns > 0 else (
            comp_toks / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
        )
        return LLMResponse(
            content=content,
            model=target_model,
            backend="ollama",
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            tokens_per_sec=round(tps, 2),
        )

    # OpenAI-compatible path for LiteLLM proxy or vLLM
    base = settings.litellm_base_url if settings.llm_backend == "litellm" else settings.vllm_base_url
    url = f"{base.rstrip('/')}/chat/completions" if base.rstrip("/").endswith("/v1") else f"{base.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": target_model,
        "messages": messages,
        "temperature": temp,
        "max_tokens": tokens,
    }
    with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    content = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    comp_toks = int(usage.get("completion_tokens", 0))
    tps = (comp_toks / (elapsed_ms / 1000.0)) if elapsed_ms > 0 and comp_toks > 0 else 0.0
    return LLMResponse(
        content=content,
        model=target_model,
        backend=settings.llm_backend,
        latency_ms=round(elapsed_ms, 2),
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=comp_toks,
        tokens_per_sec=round(tps, 2),
    )


def get_langchain_llm(model: Optional[str] = None):
    """Return a LangChain ChatOllama instance tuned for local inference."""
    settings = get_settings()
    from langchain_ollama import ChatOllama

    kwargs: Dict[str, Any] = dict(
        model=model or settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature,
        num_ctx=settings.num_ctx,
        num_gpu=settings.num_gpu,
        num_predict=settings.max_tokens,
    )
    try:
        # SPEED: disable qwen3 hidden reasoning (needs a recent langchain-ollama)
        return ChatOllama(**kwargs, reasoning=False)
    except Exception as exc:
        logger.warning("ChatOllama reasoning=False not supported (%s); using defaults.", exc)
        return ChatOllama(**kwargs)


def get_llamaindex_llm(model: Optional[str] = None):
    """Return a LlamaIndex Ollama LLM instance tuned for local inference."""
    settings = get_settings()
    from llama_index.llms.ollama import Ollama

    return Ollama(
        model=model or settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature,
        context_window=settings.num_ctx,
        request_timeout=settings.llm_timeout_seconds,
    )