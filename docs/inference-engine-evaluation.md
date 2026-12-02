# Written Integration Recommendation: Open-Source Inference Engines & Quantization

## 1. Inference Engine Evaluation (Ollama vs. vLLM vs. llama.cpp vs. LMDeploy vs. TGI)

| Engine | Backend / Runtime | Best Workload Fit | Strengths | Limitations | Recommendation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ollama** | `llama.cpp` + Go server | Single-node / 1-2 GPU on-prem clusters, rapid model swaps | Simple `Modelfile` versioning, native GGUF (`Q4_K_M`, `Q8_0`), automatic VRAM offloading, OpenAI-compatible API | Lower max concurrent batch throughput than continuous-batching FP16/AWQ engines | **Primary Engine** for current GPU server nodes |
| **llama.cpp (standalone)** | C++ / CUDA `llama-server` | Ultra-low-overhead single-model serving or custom C++ tuning | Zero Go wrapper overhead, fine-grained KV-cache & flash-attention flags | Manual model registry management, fewer multi-model lifecycle ergonomics | Use for custom kernel profiling or edge CPU/GPU nodes |
| **vLLM** | PagedAttention + Continuous Batching | High-concurrency multi-user traffic & multi-GPU tensor parallelism | Highest throughput under concurrent requests, native `--tensor-parallel-size`, Prometheus metrics | Requires FP16/AWQ/GPTQ weights (higher VRAM than GGUF `Q4_K_M`) | **Upgrade Path** (`k8s/03-vllm-eval.yaml`) when scaling to multi-GPU nodes |
| **LMDeploy** | TurboMind / PyTorch | High-throughput Qwen/InternLM serving with W4A16 | Strong W4A16 KV-cache quantization | Smaller community ecosystem for Hermes/OpenClaw tooling | Secondary candidate for Qwen-heavy multi-GPU benchmarks |
| **TGI (HuggingFace)** | Rust + PyTorch / FlashAttention | Standardized HF container deployments | Mature Docker/K8s integration and token streaming | Heavier memory footprint on 16-24 GB GPUs compared to GGUF | Evaluate only if standardized on HuggingFace Hub safetensors |

### Decision
- **Current Production:** Deploy **Ollama (`llama.cpp` backend)** behind **LiteLLM** for uniform OpenAI-compatible routing, `Modelfile` version control across `Qwen3`, `Mistral`, and `LLaMA`, and fast `Q4_K_M` / `Q8_0` switching.
- **Future Multi-GPU Scale:** Enable `k8s/03-vllm-eval.yaml` with `--tensor-parallel-size 2` once multi-GPU nodes are provisioned, routing high-concurrency traffic via LiteLLM.

---

## 2. Quantization Trade-Offs (GGUF vs. GPTQ vs. AWQ)

| Format | Target Engine | Typical Bits | VRAM (8B Model) | Quality / Perplexity | Operational Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GGUF `Q4_K_M`** | Ollama / `llama.cpp` | 4-bit mixed | ~5.5 - 6.0 GB | Very strong general + RAG accuracy | Best latency-to-VRAM ratio on single 16-24 GB GPUs; leaves headroom for `8192` context + `bge-m3` embeddings |
| **GGUF `Q8_0`** | Ollama / `llama.cpp` | 8-bit | ~9.0 - 9.5 GB | Near-FP16 fidelity | Recommended for complex multi-step tool-calling & verification agents (`Modelfile.llama`) |
| **AWQ** | vLLM / LMDeploy | 4-bit activation-aware | ~5.5 - 6.5 GB | Excellent on high-batch GPU serving | Requires GPU CUDA kernels; ideal when migrating to vLLM |
| **GPTQ** | vLLM / ExLlama | 4-bit post-training | ~5.5 - 6.5 GB | Good, slightly sensitive to calibration data | Superseded by AWQ for vLLM and GGUF for Ollama |
