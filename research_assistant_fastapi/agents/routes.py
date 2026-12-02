"""Agentic execution endpoints."""

from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from agents.graph import run_agent_workflow

router = APIRouter()


class AgentRunRequest(BaseModel):
    query: str = Field(..., min_length=1)
    use_web_search: Optional[bool] = None


@router.post("/run/")
async def run_agent(payload: AgentRunRequest):
    """Run the multi-agent LangGraph research pipeline with tool trace and verification."""
    return run_agent_workflow(query=payload.query, use_web_search=payload.use_web_search)
