# Hermes Agent Integration (`nousresearch/hermes-agent`)

Hermes runs on **CPU worker nodes** in Kubernetes (and as a dedicated service in `docker-compose.yml`), leaving GPU nodes dedicated to **Ollama / vLLM**.

## Connection Architecture
1. Hermes reads [`config.yaml`](config.yaml) and targets the **LiteLLM OpenAI-compatible gateway** (`http://litellm:4000/v1`) backed by **Ollama (`qwen3:8b-q4_K_M`, `mistral:7b-instruct-q4_K_M`, `llama3.1:8b-instruct-q8_0`)**.
2. Hermes invokes the FastAPI RAG & LangGraph tools (`http://backend:5000/api/rag/ask/`, `http://backend:5000/api/agents/run/`) and **SearXNG** (`http://searxng:8080/search`).

## Local Launch
```bash
pip install hermes-agent
hermes --config hermes/config.yaml
```
