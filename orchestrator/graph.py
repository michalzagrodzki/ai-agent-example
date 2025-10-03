from __future__ import annotations

import os
from typing import Any, TypedDict, cast

from langgraph.graph import END, StateGraph

from orchestrator import prompts, tools
from orchestrator.models import OrchestratorState


class GraphState(TypedDict, total=False):
    message: str
    fetch_url: str
    sink_url: str
    limit: int
    fetched_data: list[dict[str, Any]]
    transformed_records: list[dict[str, Any]]
    sink_result: dict[str, Any]
    status: str
    errors: list[str]
    fetch_prompt: str


def _ensure_errors(state: GraphState) -> None:
    if "errors" not in state or state["errors"] is None:
        state["errors"] = []


def _append_error(state: GraphState, message: str) -> GraphState:
    _ensure_errors(state)
    state["errors"].append(message)
    state["status"] = "error"
    return state


def _fetch_agent(state: GraphState) -> GraphState:
    next_state: GraphState = {**state}
    next_state["status"] = "fetching"
    next_state["fetch_prompt"] = prompts.FETCH_AGENT_PROMPT

    fetch_url = next_state.get("fetch_url") or os.getenv("FETCH_URL")
    if not fetch_url:
        return _append_error(next_state, "FETCH_URL environment variable is not set")

    try:
        fetched_data = tools.fetch_from_source(fetch_url)
    except Exception as exc:  # noqa: BLE001 - propagate context back to caller
        return _append_error(next_state, f"FetchAgent failed: {exc}")

    next_state["fetched_data"] = fetched_data
    next_state["status"] = "fetched"
    return next_state


def _post_agent(state: GraphState) -> GraphState:
    next_state: GraphState = {**state}
    if next_state.get("status") == "error":
        return next_state

    fetched_data = next_state.get("fetched_data", [])
    if not fetched_data:
        return _append_error(next_state, "FetchAgent did not supply data")

    limit = next_state.get("limit") or 5
    transformed_records = [
        {
            "source_id": item.get("id"),
            "title": item.get("title"),
            "status": "done" if item.get("completed") else "inbox",
        }
        for item in fetched_data[:limit]
        if isinstance(item, dict)
    ]

    if not transformed_records:
        return _append_error(next_state, "No valid records found in fetched data")

    next_state["transformed_records"] = transformed_records

    sink_url = next_state.get("sink_url") or os.getenv("SINK_URL")
    if not sink_url:
        return _append_error(next_state, "SINK_URL environment variable is not set")

    payload = {
        "records": transformed_records,
        "prompt": prompts.POST_AGENT_PROMPT,
    }

    try:
        sink_response = tools.post_to_sink(sink_url, payload)
    except Exception as exc:  # noqa: BLE001 - propagate context back to caller
        return _append_error(next_state, f"PostAgent failed: {exc}")

    next_state["sink_result"] = sink_response
    next_state["status"] = "completed"
    return next_state


class OrchestratorGraph:
    """LangGraph wrapper orchestrating FetchAgent and PostAgent."""

    def __init__(self) -> None:
        graph = StateGraph(GraphState)
        graph.add_node("fetch_agent", _fetch_agent)
        graph.add_node("post_agent", _post_agent)
        graph.set_entry_point("fetch_agent")
        graph.add_edge("fetch_agent", "post_agent")
        graph.add_edge("post_agent", END)
        self._graph = graph.compile()

    def run(self, state: OrchestratorState | GraphState) -> OrchestratorState:
        if isinstance(state, OrchestratorState):
            payload: GraphState = cast(GraphState, state.model_dump())
        else:
            payload = cast(GraphState, state)

        result = self._graph.invoke(payload)
        return OrchestratorState(**result)


graph = OrchestratorGraph()
