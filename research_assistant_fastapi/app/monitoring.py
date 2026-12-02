"""Prometheus metrics and NVIDIA GPU / Ollama VRAM monitoring endpoints."""

import logging
import shutil
import subprocess
from typing import Any, Dict, List

import httpx
import psutil
from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from app.config import get_settings

logger = logging.getLogger(__name__)
router = APIRouter()

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

    RAG_REQUESTS = Counter("rag_requests_total", "Total RAG query requests")
    RAG_LATENCY = Histogram("rag_request_latency_seconds", "RAG query latency in seconds")
    RAG_HITS = Counter("rag_retrieval_hits_total", "Total retrieved chunks returned")
    AGENT_TOOL_CALLS = Counter("agent_tool_calls_total", "Agent tool invocations", ["tool_name"])
    _PROM_ENABLED = True
except ImportError:
    _PROM_ENABLED = False


def record_rag_metrics(latency_seconds: float, hit_count: int) -> None:
    if not _PROM_ENABLED:
        return
    RAG_REQUESTS.inc()
    RAG_LATENCY.observe(max(0.0, latency_seconds))
    RAG_HITS.inc(max(0, hit_count))


def record_agent_tool_call(tool_name: str) -> None:
    if not _PROM_ENABLED:
        return
    AGENT_TOOL_CALLS.labels(tool_name=tool_name).inc()


def query_nvidia_smi() -> List[Dict[str, Any]]:
    """Collect GPU utilization, VRAM allocation, temperature, and driver info via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return []
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=5)
    except Exception as exc:
        logger.debug("nvidia-smi query failed: %s", exc)
        return []

    gpus: List[Dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 8:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "driver_version": parts[2],
                    "vram_total_mb": int(parts[3]),
                    "vram_used_mb": int(parts[4]),
                    "vram_free_mb": int(parts[5]),
                    "gpu_utilization_pct": int(parts[6]),
                    "temperature_c": int(parts[7]),
                }
            )
    return gpus


def query_ollama_loaded_models() -> List[Dict[str, Any]]:
    """Inspect active models currently loaded into GPU VRAM by Ollama (/api/ps)."""
    settings = get_settings()
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{settings.ollama_base_url.rstrip('/')}/api/ps")
            if resp.status_code == 200:
                return resp.json().get("models", [])
    except Exception:
        pass
    return []


@router.get("/metrics")
async def prometheus_metrics():
    """Expose Prometheus scrape endpoint."""
    if not _PROM_ENABLED:
        return PlainTextResponse("# prometheus_client not installed\n")
    return PlainTextResponse(generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)


@router.get("/api/infra/gpu")
async def gpu_telemetry() -> Dict[str, Any]:
    """Return host CPU/RAM, NVIDIA GPU VRAM/utilization, and loaded Ollama models."""
    vm = psutil.virtual_memory()
    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "gpus": query_nvidia_smi(),
        "ollama_loaded_models": query_ollama_loaded_models(),
    }
