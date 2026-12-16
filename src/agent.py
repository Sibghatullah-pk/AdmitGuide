"""Starter LangGraph state machine with local session memory."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.schemas import CounselorResponse, StudentProfile

try:
    from src.retriever import search_prospectus
except ImportError:
    def search_prospectus(query: str, university: str | None = None) -> dict[str, Any]:
        return {
            "found": False,
            "answer_context": "Not found in prospectus.",
            "citations": [],
        }

try:
    from src.tools import calculate_merit_tool, recommend_programmes_tool
except ImportError:
    calculate_merit_tool = None
    recommend_programmes_tool = None


class AgentState(TypedDict, total=False):
    user_message: str
    profile: StudentProfile
    messages: list[dict[str, str]]
    citations: list[str]
    answer: str
    response: CounselorResponse


def extract_profile_node(state: AgentState) -> AgentState:
    """Starter: parse user-provided marks/preferences into the shared profile."""
    return {"profile": state.get("profile", StudentProfile())}


def router_agent_node(state: AgentState) -> AgentState:
    """Starter: route a request to retrieval, merit tools, or an answer."""
    return {"answer": "Agent orchestration is not implemented yet."}


def tool_node(state: AgentState) -> AgentState:
    """Starter: execute the selected retrieval or deterministic merit tool."""
    return state


def safety_guardrail_node(state: AgentState) -> AgentState:
    """Starter: enforce exact no-context fallback and non-promise disclaimer."""
    answer = state.get("answer", "")
    if not state.get("citations") and "Not found in prospectus." not in answer:
        answer = "Not found in prospectus."
    if "eligib" in answer.lower() and "not a guarantee" not in answer.lower():
        answer += "\n\nThis is non-binding guidance and does not guarantee admission."
    response = CounselorResponse(
        reply_markdown=answer,
        updated_profile=state.get("profile", StudentProfile()),
        citations=state.get("citations", []),
    )
    return {"answer": answer, "response": response}


def build_graph() -> Any:
    """Compile the starter graph with process-local checkpoint memory."""
    builder = StateGraph(AgentState)
    builder.add_node("extract_profile_node", extract_profile_node)
    builder.add_node("router_agent_node", router_agent_node)
    builder.add_node("tool_node", tool_node)
    builder.add_node("safety_guardrail_node", safety_guardrail_node)
    builder.add_edge(START, "extract_profile_node")
    builder.add_edge("extract_profile_node", "router_agent_node")
    builder.add_edge("router_agent_node", "tool_node")
    builder.add_edge("tool_node", "safety_guardrail_node")
    builder.add_edge("safety_guardrail_node", END)
    return builder.compile(checkpointer=MemorySaver())
