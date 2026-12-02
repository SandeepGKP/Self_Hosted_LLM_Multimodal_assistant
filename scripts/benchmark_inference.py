"""Benchmark throughput (tokens/sec) and latency across GGUF quantizations on Ollama."""

import argparse
import json
import time
from typing import List

import httpx


def benchmark_model(base_url: str, model: str, prompt: str, num_ctx: int, num_batch: int, runs: int) -> dict:
    latencies: List[float] = []
    tps_values: List[float] = []

    for _ in range(runs):
        t0 = time.perf_counter()
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{base_url.rstrip('/')}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "num_ctx": num_ctx,
                        "num_batch": num_batch,
                        "temperature": 0.1,
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        eval_count = int(data.get("eval_count", 0))
        eval_ns = int(data.get("eval_duration", 0) or 0)
        tps = (eval_count / (eval_ns / 1e9)) if eval_ns > 0 else 0.0
        latencies.append(elapsed_ms)
        tps_values.append(tps)

    return {
        "model": model,
        "num_ctx": num_ctx,
        "num_batch": num_batch,
        "runs": runs,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
        "avg_tokens_per_sec": round(sum(tps_values) / len(tps_values), 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark self-hosted Ollama GGUF models")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--models", nargs="+", default=["qwen3:8b-q4_K_M", "mistral:7b-instruct-q4_K_M", "llama3.1:8b-instruct-q8_0"])
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--num-batch", type=int, default=512)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    prompt = "Summarize the key architectural trade-offs between GGUF Q4_K_M and Q8_0 quantization for RAG serving."
    results = [
        benchmark_model(args.base_url, m, prompt, args.num_ctx, args.num_batch, args.runs)
        for m in args.models
    ]
    print(json.dumps(results, indent=2))
