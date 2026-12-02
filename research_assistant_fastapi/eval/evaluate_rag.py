"""RAG retrieval accuracy, latency, and groundedness evaluation harness."""

import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from rag.vector_store import HybridVectorStore


def _keyword_recall(retrieved_texts: List[str], expected_keywords: List[str]) -> float:
    if not expected_keywords:
        return 1.0
    combined = " ".join(retrieved_texts).lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in combined)
    return hits / len(expected_keywords)


def _reciprocal_rank(retrieved_texts: List[str], expected_doc: str) -> float:
    target = expected_doc.strip().lower()[:60]
    for rank, text in enumerate(retrieved_texts, start=1):
        if target in text.lower():
            return 1.0 / rank
    return 0.0


def _groundedness_score(answer: str, context_texts: List[str]) -> float:
    """Estimate fraction of substantive answer tokens grounded in retrieved context."""
    tokens = set(re.findall(r"[a-zA-Z0-9]{4,}", answer.lower()))
    if not tokens:
        return 0.0
    ctx_tokens = set(re.findall(r"[a-zA-Z0-9]{4,}", " ".join(context_texts).lower()))
    return len(tokens & ctx_tokens) / len(tokens)


def run_retrieval_evaluation(
    dataset_path: Optional[str] = None,
    top_k: int = 3,
    embed_fn=None,
) -> Dict[str, Any]:
    """Evaluate Recall@k, MRR, and retrieval latency against an enterprise benchmark set."""
    path = Path(dataset_path or Path(__file__).parent / "sample_dataset.json")
    samples = json.loads(path.read_text(encoding="utf-8"))

    # Use deterministic bag-of-hash embedding fallback when offline/unit-testing
    if embed_fn is None:
        from rag.embedding import generate_embedding

        embed_fn = generate_embedding

    store = HybridVectorStore()
    store.clear()
    docs = [s["document"] for s in samples]
    metas = [{"id": s["id"], "domain": s["domain"]} for s in samples]
    embeddings = [embed_fn(d) for d in docs]
    store.add_documents(docs, metadatas=metas, embeddings=embeddings)

    recalls: List[float] = []
    mrrs: List[float] = []
    latencies_ms: List[float] = []
    per_sample: List[Dict[str, Any]] = []

    for sample in samples:
        start = time.perf_counter()
        q_emb = embed_fn(sample["question"])
        hits = store.hybrid_search(sample["question"], query_embedding=q_emb, top_k=top_k, rerank=False)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        hit_texts = [h.text for h in hits]
        recall = _keyword_recall(hit_texts, sample["expected_keywords"])
        mrr = _reciprocal_rank(hit_texts, sample["document"])
        recalls.append(recall)
        mrrs.append(mrr)
        latencies_ms.append(elapsed_ms)
        per_sample.append(
            {
                "id": sample["id"],
                "domain": sample["domain"],
                "recall_at_k": round(recall, 4),
                "mrr": round(mrr, 4),
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    store.clear()
    return {
        "samples": len(samples),
        "top_k": top_k,
        "mean_recall_at_k": round(statistics.mean(recalls), 4) if recalls else 0.0,
        "mean_mrr": round(statistics.mean(mrrs), 4) if mrrs else 0.0,
        "p50_latency_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
        "details": per_sample,
    }


if __name__ == "__main__":
    print(json.dumps(run_retrieval_evaluation(), indent=2))
