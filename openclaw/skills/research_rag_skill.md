# OpenClaw Skill: Hybrid RAG + SearXNG Research

Use this skill whenever a user asks questions over uploaded enterprise PDFs, OCR-extracted images, or live web research.

## Endpoints
- **Grounded RAG (OpenAI-compatible):** `POST http://backend:5000/v1/chat/completions` with `"model": "research-rag-agent"`.
- **Multi-Agent Verification Pipeline:** `POST http://backend:5000/api/agents/run/` with `{"query": "<question>", "use_web_search": true}`.
- **Direct SearXNG Search:** `GET http://searxng:8080/search?q=<query>&format=json`.

## Guardrails
- Never bypass citation checks. Always preserve `[Doc: <filename> p.<page>]` and `[Web: <url>]` citations.
