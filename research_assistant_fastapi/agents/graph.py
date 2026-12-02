"""Multi-agent LangGraph workflow: planner -> retriever -> synthesizer -> verifier."""

import json
import logging
import time
from typing import Any, Dict, List, Optional, TypedDict

from agents.prompts import (
    PLANNER_SYSTEM_PROMPT,
    SYNTHESIZER_SYSTEM_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
)
from agents.tools import (
    tool_search_documents,
    tool_search_web,
    tool_verify_groundedness,
)
from app.config import get_settings
from app.monitoring import record_agent_tool_call
from rag.llm_client import chat_completion

logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    query: str
    force_web_search: Optional[bool]
    plan: Dict[str, Any]
    doc_hits: List[Dict[str, Any]]
    web_hits: List[Dict[str, Any]]
    draft_answer: str
    final_answer: str
    verification: Dict[str, Any]
    trace: List[Dict[str, Any]]


def _parse_json_block(raw: str, default: Dict[str, Any]) -> Dict[str, Any]:
    raw = raw.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            pass
    return default


def _planner_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    query = state["query"]
    default_plan = {
        "use_docs": True,
        "use_web": bool(state.get("force_web_search")),
        "sub_queries": [query],
    }

    try:
        resp = chat_completion(
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            temperature=0.0,
            max_tokens=256,
        )
        plan = _parse_json_block(resp.content, default_plan)
    except Exception as exc:
        logger.warning("Planner LLM call failed (%s); using deterministic plan.", exc)
        plan = default_plan

    if state.get("force_web_search") is not None:
        plan["use_web"] = bool(state["force_web_search"])
    if not plan.get("sub_queries"):
        plan["sub_queries"] = [query]

    trace = list(state.get("trace", []))
    trace.append(
        {
            "node": "planner",
            "plan": plan,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    )
    return {**state, "plan": plan, "trace": trace}


def _retriever_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    plan = state.get("plan", {})
    sub_queries = plan.get("sub_queries") or [state["query"]]
    doc_hits: List[Dict[str, Any]] = []
    web_hits: List[Dict[str, Any]] = []

    if plan.get("use_docs", True):
        seen_texts = set()
        for sq in sub_queries[:3]:
            record_agent_tool_call("search_documents")
            for hit in tool_search_documents(sq):
                if hit["text"] not in seen_texts:
                    seen_texts.add(hit["text"])
                    doc_hits.append(hit)

    settings = get_settings()
    should_web = plan.get("use_web", False) or (settings.searxng_enabled and not doc_hits)
    if should_web:
        for sq in sub_queries[:2]:
            record_agent_tool_call("search_web")
            web_hits.extend(tool_search_web(sq))

    trace = list(state.get("trace", []))
    trace.append(
        {
            "node": "retriever",
            "doc_hits": len(doc_hits),
            "web_hits": len(web_hits),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    )
    return {**state, "doc_hits": doc_hits, "web_hits": web_hits, "trace": trace}


def _synthesizer_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    doc_hits = state.get("doc_hits", [])
    web_hits = state.get("web_hits", [])

    if not doc_hits and not web_hits:
        draft = "No relevant document or SearXNG web evidence was found for this query."
    else:
        doc_ctx = "\n\n".join(
            f"[Doc: {d['filename']} p.{d['page_number']}] {d['text']}" for d in doc_hits
        )
        web_ctx = "\n\n".join(
            f"[Web: {w['url']}] {w['title']}: {w['snippet']}" for w in web_hits
        )
        prompt = f"### Document Evidence\n{doc_ctx or 'None'}\n\n### Web Evidence\n{web_ctx or 'None'}\n\n### Question\n{state['query']}"
        resp = chat_completion(
            messages=[
                {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
        )
        draft = resp.content

    trace = list(state.get("trace", []))
    trace.append(
        {
            "node": "synthesizer",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    )
    return {**state, "draft_answer": draft, "trace": trace}


def _verifier_node(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    draft = state.get("draft_answer", "")
    evidence = [d["text"] for d in state.get("doc_hits", [])] + [
        w["snippet"] for w in state.get("web_hits", [])
    ]

    record_agent_tool_call("verify_groundedness")
    heuristic = tool_verify_groundedness(draft, evidence)
    final_answer = draft
    llm_check: Dict[str, Any] = {"grounded": heuristic["is_well_grounded"], "unsupported_claims": []}

    if evidence and not heuristic["is_well_grounded"]:
        try:
            verify_prompt = (
                f"Evidence:\n{chr(10).join(evidence[:6])}\n\n"
                f"Draft Answer:\n{draft}"
            )
            resp = chat_completion(
                messages=[
                    {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
                    {"role": "user", "content": verify_prompt},
                ],
                temperature=0.0,
                max_tokens=512,
            )
            parsed = _parse_json_block(resp.content, llm_check)
            llm_check = parsed
            if not parsed.get("grounded", True) and parsed.get("revised_answer"):
                final_answer = parsed["revised_answer"]
        except Exception as exc:
            logger.debug("LLM verifier skipped: %s", exc)

    verification = {**heuristic, **llm_check}
    trace = list(state.get("trace", []))
    trace.append(
        {
            "node": "verifier",
            "verification": verification,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    )
    return {**state, "final_answer": final_answer, "verification": verification, "trace": trace}


def run_agent_workflow(query: str, use_web_search: Optional[bool] = None) -> Dict[str, Any]:
    """Execute the multi-agent pipeline using LangGraph (with native state fallback)."""
    initial: AgentState = {
        "query": query,
        "force_web_search": use_web_search,
        "trace": [],
    }

    try:
        from langgraph.graph import END, StateGraph

        builder = StateGraph(AgentState)
        builder.add_node("planner", _planner_node)
        builder.add_node("retriever", _retriever_node)
        builder.add_node("synthesizer", _synthesizer_node)
        builder.add_node("verifier", _verifier_node)
        builder.set_entry_point("planner")
        builder.add_edge("planner", "retriever")
        builder.add_edge("retriever", "synthesizer")
        builder.add_edge("synthesizer", "verifier")
        builder.add_edge("verifier", END)
        graph = builder.compile()
        result = graph.invoke(initial)
        engine = "langgraph"
    except ImportError:
        state = _planner_node(initial)
        state = _retriever_node(state)
        state = _synthesizer_node(state)
        result = _verifier_node(state)
        engine = "native-state-graph"

    return {
        "answer": result.get("final_answer", ""),
        "engine": engine,
        "doc_hits": result.get("doc_hits", []),
        "web_hits": result.get("web_hits", []),
        "verification": result.get("verification", {}),
        "trace": result.get("trace", []),
    }
