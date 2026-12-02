"""OpenAI-compatible /v1 API endpoints for LibreChat, Hermes, and OpenClaw integration."""

import json
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import get_settings
from rag.pipeline import run_rag_pipeline

router = APIRouter()


class ChatMessageInput(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessageInput]
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    stream: bool = False
    use_web_search: Optional[bool] = None


@router.get("/models")
async def list_models() -> Dict[str, Any]:
    """Expose hosted open-source models and the RAG-augmented endpoint to LibreChat/Hermes."""
    settings = get_settings()
    now = int(time.time())
    model_ids = [
        "research-rag-agent",
        settings.llm_model,
        settings.fallback_llm_model,
    ]
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": now,
                "owned_by": "self-hosted-open-source",
            }
            for model_id in dict.fromkeys(model_ids)
        ],
    }


@router.post("/chat/completions")
async def openai_chat_completions(body: ChatCompletionRequest):
    """OpenAI-compatible chat completion endpoint backed by Hybrid RAG + SearXNG."""
    settings = get_settings()
    user_messages = [m.content for m in body.messages if m.role == "user"]
    query = user_messages[-1] if user_messages else (body.messages[-1].content if body.messages else "")
    result = run_rag_pipeline(query, use_web_search=body.use_web_search)

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    model_name = body.model or settings.llm_model
    content = result["answer"]

    if body.stream:
        def event_stream():
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
        "rag_metadata": {
            "citations": result["citations"],
            "web_sources": result["web_sources"],
            "metrics": result["metrics"],
        },
    }
