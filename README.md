# Open-Source Multi-Modal Research & Agentic AI Platform

A **100% open-source, self-hosted** LLM inference, hybrid RAG, and multi-agent research stack engineered for on-premise GPU clusters and Kubernetes — with **zero proprietary model APIs** (no OpenAI, Anthropic, Gemini, Groq, or managed cloud vector DBs).

---

## Architecture Overview

```text
                    +-------------------------------------------+
                    |   Traefik Ingress + MetalLB LoadBalancer  |
                    +---------------------+---------------------+
                                          |
        +---------------------------------+---------------------------------+
        |                                 |                                 |
        v                                 v                                 v
+---------------+               +-------------------+             +------------------+
| LibreChat MIT |               |  FastAPI Backend  |             |  React Frontend  |
|  (Port 3080)  |               |   (Port 5000)     |             |   (Port 3000)    |
+-------+-------+               | - /api/rag/ask/   |             +--------+---------+
        |                       | - /api/agents/run/|                      |
        |                       | - /v1/chat/compl. |<---------------------+
        |                       | - /metrics & /gpu |
        |                       +----+----+----+----+
        |                            |    |    |
        v                            v    v    v
+---------------+          +---------+----+----+---------+
| LiteLLM Proxy |          | Hybrid Vector & Search      |
|  (Port 4000)  |          | - ChromaDB + FAISS + BM25   |
+-------+-------+          | - Cross-Encoder Reranker    |
        |                  | - SearXNG Web Search (8080) |
        |                  +-----------------------------+
        |
        +--------------------+--------------------+
        |                    |                    |
        v                    v                    v
+---------------+   +----------------+   +----------------+
| Ollama (GPU)  |   | Hermes Agent   |   | OpenClaw       |
| llama.cpp     |   | (CPU Worker)   |   | (CPU Worker)   |
| Qwen3/Mistral |   +----------------+   +----------------+
| LLaMA (GGUF)  |
+---------------+
```

---

## Key Capabilities

- **Self-Hosted LLM Serving (`ollama/`, `litellm/`, `models/`):**
  - **Ollama (`llama.cpp` backend)** hosting **Qwen3**, **Mistral**, and **LLaMA** in **GGUF (`Q4_K_M`, `Q8_0`)** quantization with tuned `num_ctx`, `num_gpu`, and `num_batch`.
  - **LiteLLM** OpenAI-compatible gateway + optional **vLLM** multi-GPU tensor-parallelism deployment (`k8s/03-vllm-eval.yaml`).
- **Hybrid RAG Pipeline (`research_assistant_fastapi/rag/`):**
  - Modular **LangChain** and **LlamaIndex** orchestration (`RAG_FRAMEWORK=langchain|llamaindex`).
  - **ChromaDB + Persistent FAISS + BM25** Reciprocal Rank Fusion (`hybrid_search`) + **Cross-Encoder Re-ranking** (`BAAI/bge-reranker-v2-m3`).
  - **SearXNG** self-hosted web search augmentation (`rag/web_search.py`).
  - Preserved document ingestion for PDF (`PyMuPDF`), TXT, and image OCR (`extract_text_from_image` + `/api/documents/tesseract_view/`).
- **Agentic AI (`research_assistant_fastapi/agents/`, `hermes/`, `openclaw/`):**
  - **LangGraph** multi-agent pipeline (`planner -> retriever -> synthesizer -> verifier`) with execution traces and groundedness verification.
  - **Nous Research Hermes (`nousresearch/hermes-agent`)** and **OpenClaw** configs running on CPU worker nodes against LiteLLM/Ollama + RAG endpoints.
- **Open-Source Front-End & Observability:**
  - **LibreChat (MIT)** (`librechat/librechat.yaml`) wired to `/v1/chat/completions`, LiteLLM, and SearXNG.
  - Prometheus `/metrics`, `/api/infra/gpu` (`nvidia-smi` + Ollama `/api/ps`), and Kubernetes **DCGM Exporter**.
- **Infrastructure-as-Code (`k8s/`, `helm/ai-stack/`, `infra/ubuntu/`):**
  - Docker Compose GPU stack, Kubernetes manifests with **node taints/tolerations** (GPU vs. CPU nodes), **Longhorn** storage, **Traefik + MetalLB** ingress, **Helm chart**, and **Ubuntu 22.04 LTS + NVIDIA Driver 550/560 + CUDA 12.x** setup scripts.

---

## Quick Start

### 1. Local / Docker Compose
```bash
cp .env.example .env
# In frontend set VITE_BACKEND_URL to http://localhost:8000  for local setup
# In backend set DATABASE_URL = "sqlite:///./local.db" for local setup

# Standard / Windows Docker Desktop:
docker compose up -d --build

# Or with NVIDIA GPU passthrough on GPU nodes:
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build

./ollama/pull-models.sh
```

### 2. Run Backend Locally
```bash
cd research_assistant_fastapi
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 5000 --reload
```

### 3. Deploy on Kubernetes / Helm
```bash
# Raw manifests
kubectl apply -f k8s/

# Or via Helm
helm upgrade --install ai-stack ./helm/ai-stack --create-namespace
```

### 4. Run Tests, RAG Evaluation & Benchmarks
```bash
cd research_assistant_fastapi
pytest -v

# Retrieval accuracy (Recall@k, MRR, p50 latency)
python -m eval.evaluate_rag

# Inference throughput across GGUF quantizations
python ../scripts/benchmark_inference.py
```

---

## Technical Documentation
- [Architecture & Cluster Topology](docs/architecture.md)
- [Inference Engine & Quantization Integration Recommendation](docs/inference-engine-evaluation.md)
