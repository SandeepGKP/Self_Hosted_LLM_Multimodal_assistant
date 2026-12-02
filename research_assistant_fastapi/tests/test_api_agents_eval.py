"""API, OpenAI-compat, agentic workflow, SearXNG, and RAG evaluation tests."""

from fastapi.testclient import TestClient

from eval.evaluate_rag import run_retrieval_evaluation
from main import app
from rag.llm_client import LLMResponse
from rag.web_search import WebSearchResult


def _deterministic_embed(text: str):
    vec = [0.0] * 16
    for token in text.lower().split():
        vec[hash(token) % 16] += 1.0
    return vec


def test_health_and_preserved_tesseract_route():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    ocr_diag = client.get("/api/documents/tesseract_view/")
    assert ocr_diag.status_code == 200
    assert "Tesseract path:" in ocr_diag.text


def test_upload_rag_ask_and_openai_compat(monkeypatch, tmp_path):
    monkeypatch.setattr("rag.vector_store.generate_embeddings", lambda texts: [_deterministic_embed(t) for t in texts])
    monkeypatch.setattr("rag.pipeline.generate_embedding", _deterministic_embed)
    monkeypatch.setattr(
        "rag.pipeline._generate_with_framework",
        lambda query, context_block, framework: LLMResponse(
            content="Daily limit is KES 150,000 [Doc: kyc.txt p.1].",
            model="qwen3:8b-q4_K_M",
            backend="ollama",
            latency_ms=12.5,
            tokens_per_sec=45.0,
        ),
    )

    client = TestClient(app)
    upload_resp = client.post(
        "/api/documents/upload/",
        files={"file": ("kyc.txt", b"Tier 2 KYC accounts have a daily limit of KES 150,000.", "text/plain")},
    )
    assert upload_resp.status_code == 200
    assert upload_resp.json()["status"] == "success"

    # Backward-compatible frontend endpoint
    ask_resp = client.post("/api/rag/ask/", json={"question": "What is the Tier 2 KYC daily limit?"})
    assert ask_resp.status_code == 200
    body = ask_resp.json()
    assert "KES 150,000" in body["answer"]["answer"]
    assert len(body["answer"]["context_used"]) >= 1

    # OpenAI-compatible endpoint for LibreChat / Hermes / OpenClaw
    v1_models = client.get("/v1/models")
    assert v1_models.status_code == 200
    assert any(m["id"] == "research-rag-agent" for m in v1_models.json()["data"])

    v1_chat = client.post(
        "/v1/chat/completions",
        json={"model": "research-rag-agent", "messages": [{"role": "user", "content": "Tier 2 KYC limit?"}]},
    )
    assert v1_chat.status_code == 200
    assert "KES 150,000" in v1_chat.json()["choices"][0]["message"]["content"]


def test_agent_workflow_with_searxng_and_metrics(monkeypatch):
    monkeypatch.setattr("rag.vector_store.generate_embeddings", lambda texts: [_deterministic_embed(t) for t in texts])
    monkeypatch.setattr("rag.pipeline.generate_embedding", _deterministic_embed)
    monkeypatch.setattr(
        "agents.tools.search_searxng",
        lambda query, max_results=5: [
            WebSearchResult(
                title="Ollama Docs",
                url="https://ollama.com",
                snippet="Ollama uses llama.cpp and GGUF Q4_K_M quantization.",
            )
        ],
    )
    monkeypatch.setattr(
        "agents.graph.chat_completion",
        lambda messages, **kwargs: LLMResponse(
            content='{"use_docs": true, "use_web": true, "sub_queries": ["Ollama GGUF"]}'
            if "routing planner" in messages[0]["content"]
            else "Ollama runs llama.cpp with GGUF Q4_K_M [Web: https://ollama.com].",
            model="qwen3:8b-q4_K_M",
            backend="ollama",
            latency_ms=10.0,
        ),
    )

    client = TestClient(app)
    res = client.post("/api/agents/run/", json={"query": "How does Ollama run GGUF models?", "use_web_search": True})
    assert res.status_code == 200
    data = res.json()
    assert "Q4_K_M" in data["answer"]
    assert len(data["trace"]) == 4

    gpu = client.get("/api/infra/gpu")
    assert gpu.status_code == 200
    assert "cpu_percent" in gpu.json()

    metrics = client.get("/metrics")
    assert metrics.status_code == 200


def test_retrieval_evaluation_harness():
    report = run_retrieval_evaluation(top_k=2, embed_fn=_deterministic_embed)
    assert report["samples"] == 3
    assert report["mean_recall_at_k"] > 0.8
    assert report["mean_mrr"] > 0.8
