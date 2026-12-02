#!/usr/bin/env bash
set -euo pipefail

OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
echo "Pulling open-source LLM and embedding models against ${OLLAMA_HOST}..."

MODELS=(
  "qwen3:8b-q4_K_M"
  "mistral:7b-instruct-q4_K_M"
  "llama3.1:8b-instruct-q8_0"
  "bge-m3"
  "nomic-embed-text"
)

for model in "${MODELS[@]}"; do
  echo "-> Pulling ${model}"
  ollama pull "${model}"
done

echo "Creating tuned Modelfile aliases..."
ollama create research-qwen3 -f ollama/Modelfile.qwen3
ollama create research-mistral -f ollama/Modelfile.mistral
ollama create research-llama -f ollama/Modelfile.llama
echo "Model registry sync complete."
