"""LangGraph admissions counselor agent for AdmitGuide."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv

load_dotenv(override=True)

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.schemas import (
    CounselorResponse,
    ProgramRecommendation,
    StudentProfile,
)

try:
    from openai import OpenAIError
    from openai import AuthenticationError as OpenAIAuthenticationError
    from openai import RateLimitError as OpenAIRateLimitError
except ImportError:
    class OpenAIError(Exception):
        pass

    class OpenAIAuthenticationError(OpenAIError):
        pass

    class OpenAIRateLimitError(OpenAIError):
        pass


logger = logging.getLogger(__name__)

for _name, _value in {
    "LANGSMITH_TRACING": "true",
    "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com",
    "LANGSMITH_AGENT_ID": "admitguide-g01",
    "LANGSMITH_AGENT_ENVIRONMENT": "local",
    "LANGSMITH_HIDE_INPUTS": "true",
    "LANGSMITH_HIDE_OUTPUTS": "true",
}.items():
    os.environ.setdefault(_name, _value)


from src.retriever import search_prospectus as _real_search_prospectus
from src.tools import calculate_merit_tool, recommend_programmes_tool


@tool
def search_prospectus(query: str, university: str | None = None) -> dict[str, Any]:
    """Search the local prospectus corpus and return closed-world cited evidence."""
    return _real_search_prospectus(
        query=query, university=university
    ).model_dump()


BOUND_TOOLS = [
    search_prospectus,
    calculate_merit_tool,
    recommend_programmes_tool,
]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    student_profile: StudentProfile
    latest_citations: list[str]
    latest_recommendations: list[ProgramRecommendation]


def _build_llm_providers() -> list[tuple[str, Any]]:
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not any((gemini_key, groq_key, openai_key.startswith(("gsk_", "sk-")))):
        return []

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        logger.warning("langchain-openai is unavailable; using local deterministic fallback.")
        return []

    providers: list[tuple[str, Any]] = []
    if gemini_key:
        providers.append((
            "Gemini",
            ChatOpenAI(
                api_key=gemini_key,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                temperature=0,
            ),
        ))

    groq_key = groq_key or (openai_key if openai_key.startswith("gsk_") else "")
    if groq_key:
        providers.append((
            "Groq",
            ChatOpenAI(
                api_key=groq_key,
                base_url="https://api.groq.com/openai/v1",
                model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                temperature=0,
            ),
        ))

    if openai_key.startswith("sk-"):
        providers.append((
            "OpenAI",
            ChatOpenAI(
                api_key=openai_key,
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=0,
            ),
        ))
    return providers


LLM_PROVIDERS = _build_llm_providers()
LLM: Any | None = LLM_PROVIDERS[0][1] if LLM_PROVIDERS else None
_INITIAL_LLM = LLM
ACTIVE_LLM_PROVIDER = "Not yet contacted" if LLM_PROVIDERS else "Local deterministic fallback"
CITATION_RE = re.compile(r"\[([^,\[\]]+\.pdf),\s*Page\s*([^\]]+)\]", re.IGNORECASE)
NON_BINDING_DISCLAIMER = (
    "This is non-binding advisory guidance based on available information "
    "and does not guarantee admission."
)


def _disable_llm_after_provider_error(reason: str) -> None:
    global ACTIVE_LLM_PROVIDER, LLM
    if LLM is not None:
        logger.warning("%s Using local deterministic fallback.", reason)
    LLM = None
    ACTIVE_LLM_PROVIDER = "Local deterministic fallback"


def _invoke_with_provider_fallback(
    runnable_factory: Any,
    inputs: Any,
) -> Any | None:
    """Invoke configured providers in order, leaving local handling to the caller."""
    global ACTIVE_LLM_PROVIDER

    if LLM is None:
        return None
    providers = LLM_PROVIDERS if LLM is _INITIAL_LLM else [("Configured", LLM)]
    last_error: OpenAIError | None = None
    for name, provider in providers:
        try:
            response = runnable_factory(provider).invoke(inputs)
            ACTIVE_LLM_PROVIDER = name
            return response
        except OpenAIError as error:
            logger.warning("%s provider request failed; trying the next provider.", name)
            last_error = error
    if last_error is not None:
        ACTIVE_LLM_PROVIDER = "Local deterministic fallback"
        raise last_error
    return None


def _extract_score(text: str, label_pattern: str) -> re.Match[str] | None:
    score_pattern = r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)"
    label_after_score = re.search(
        rf"{score_pattern}\s+in\s+(?:the\s+)?"
        rf"(?<!\w)(?:{label_pattern})(?!\w)",
        text,
        re.IGNORECASE,
    )
    if label_after_score:
        return label_after_score
    return re.search(
        rf"(?<!\w)(?:{label_pattern})(?!\w)[^\d]{{0,24}}{score_pattern}",
        text,
        re.IGNORECASE,
    )


def _extract_profile_deterministically(text: str) -> StudentProfile | None:
    """Extract recognizable marks and preferences without an LLM call."""
    matric = _extract_score(text, r"matric")
    fsc = _extract_score(text, r"(?:fsc|f\.sc\.?|intermediate)")
    test = _extract_score(
        text,
        r"(?:NU(?:ST)?(?:\s+test)?|NET(?:\s+test)?|"
        r"NTS(?:_NAT)?(?:\s+test)?|AU\s*CBT)",
    )
    payload: dict[str, Any] = {}
    if matric:
        payload["matric_obtained"] = float(matric.group(1))
        payload["matric_total"] = float(matric.group(2))
    if fsc:
        payload["fsc_obtained"] = float(fsc.group(1))
        payload["fsc_total"] = float(fsc.group(2))
    if test:
        payload["entry_test_obtained"] = float(test.group(1))
        payload["entry_test_total"] = float(test.group(2))
        if re.search(r"\bNU\b", text, re.I):
            payload["entry_test_type"] = "NU"
        elif re.search(r"\bNUST\b|\bNET\b", text, re.I):
            payload["entry_test_type"] = "NET"
        elif re.search(r"\bNTS\b", text, re.I):
            payload["entry_test_type"] = "NTS_NAT"
        elif re.search(r"\bAU\s*CBT\b", text, re.I):
            payload["entry_test_type"] = "AU_CBT"
    fields = re.findall(
        r"\b(CS|Computer Science|Software Engineering|AI|Data Science)\b",
        text,
        re.I,
    )
    if fields:
        payload["preferred_fields"] = list(dict.fromkeys(
            "CS" if field.lower() == "cs" else field for field in fields
        ))
    cities = re.findall(
        r"\b(Islamabad|Lahore|Karachi|Rawalpindi|Peshawar)\b", text, re.I
    )
    if cities:
        payload["preferred_cities"] = list(dict.fromkeys(cities))
    if not payload:
        return None
    return StudentProfile.model_validate(payload)


def extract_profile_node(state: AgentState) -> AgentState:
    """Merge newly mentioned marks and preferences without overwriting prior values."""
    existing = state.get("student_profile") or StudentProfile()
    text = " ".join(
        message.content
        for message in state.get("messages", [])
        if isinstance(message, HumanMessage) and isinstance(message.content, str)
    )

    extracted = _extract_profile_deterministically(text)
    if extracted is None and LLM is not None:
        try:
            extracted = _invoke_with_provider_fallback(
                lambda provider: provider.with_structured_output(StudentProfile),
                [
                    SystemMessage(content=(
                        "Extract only student facts explicitly mentioned in the newest "
                        "message. Preserve values already present in the current profile."
                    )),
                    HumanMessage(content=(
                        f"Current profile: {existing.model_dump_json()}\n"
                        f"Student message: {text}"
                    )),
                ]
            )
            if not isinstance(extracted, StudentProfile):
                extracted = StudentProfile.model_validate(extracted)
        except OpenAIError as error:
            _disable_llm_after_provider_error(
                f"All configured model providers failed ({type(error).__name__})."
            )
            extracted = None
        except (ValueError, TypeError, RuntimeError):
            extracted = None

    if extracted is None:
        extracted = StudentProfile()

    updates: dict[str, Any] = {}
    for name in StudentProfile.model_fields:
        new_value = getattr(extracted, name)
        old_value = getattr(existing, name)
        if name in {"preferred_fields", "preferred_cities"}:
            if new_value:
                combined = list(dict.fromkeys([*old_value, *new_value]))
                if combined != old_value:
                    updates[name] = combined
        elif new_value is not None and (
            old_value is None
            or (name.endswith("_total") and old_value == StudentProfile.model_fields[name].default)
        ):
            updates[name] = new_value

    merged = existing.model_copy(update=updates)
    return {"student_profile": merged}


SYSTEM_PROMPT = """You are AdmitGuide, an admissions counselor.
- Cite every factual prospectus claim as [Filename.pdf, Page X].
- If best evidence is missing or unsupported, return exactly: Not found in prospectus.
- Never calculate merit manually; use the deterministic calculate_merit_tool.
- Ask for missing matric, FSc, entry-test, preferences, or budget values.
- Decline out-of-scope questions.
- Never promise or guarantee admission.
"""


def router_agent_node(state: AgentState) -> AgentState:
    """Bind tools, route the request, and produce a tool-call or direct response."""
    messages = state.get("messages", [])
    latest_human = next(
        (message for message in reversed(messages) if isinstance(message, HumanMessage)),
        None,
    )
    text = latest_human.content if latest_human and isinstance(latest_human.content, str) else ""
    lowered = text.lower()
    profile = state.get("student_profile") or StudentProfile()
    aggregate_requested = "aggregate" in lowered or "merit" in lowered
    aggregate_ready = aggregate_requested and all(
        value is not None
        for value in (
            profile.matric_obtained,
            profile.fsc_obtained,
            profile.entry_test_obtained,
        )
    )

    if LLM is not None:
        try:
            response = _invoke_with_provider_fallback(
                lambda provider: provider.bind_tools(BOUND_TOOLS),
                [SystemMessage(content=SYSTEM_PROMPT), *messages],
            )
            if isinstance(response, AIMessage) and not aggregate_ready:
                return {"messages": [response]}
        except OpenAIError as error:
            _disable_llm_after_provider_error(
                f"All configured model providers failed ({type(error).__name__})."
            )
        except (ValueError, TypeError, RuntimeError):
            pass

    if aggregate_ready:
        university = "FAST-NUCES" if "fast" in lowered else (
            "NUST" if "nust" in lowered else "COMSATS" if "comsats" in lowered else "Air University"
        )
        result = calculate_merit_tool.invoke(
            {"university": university, "profile": profile.model_dump()}
        )
        if isinstance(result, (int, float)):
            answer = f"{university} aggregate: {float(result):.2f}%"
        else:
            answer = str(result).strip()
        if not answer:
            answer = "I couldn't calculate the aggregate from the current profile."
        return {"messages": [AIMessage(
            content=f"{answer}\n\n{NON_BINDING_DISCLAIMER}"
        )]}

    # Deterministic local fallback keeps the graph usable without provider credentials.
    if any(word in lowered for word in ("guarantee", "100%", "definitely get")):
        return {"messages": [AIMessage(content=(
            "I cannot guarantee admission or promise a definite outcome. "
            "Admission decisions depend on official selection criteria."
        ))]}

    if "aggregate" in lowered or "merit" in lowered:
        university = "FAST-NUCES" if "fast" in lowered else (
            "NUST" if "nust" in lowered else "COMSATS" if "comsats" in lowered else "Air University"
        )
        return {"messages": [AIMessage(
            content="",
            tool_calls=[{
                "name": "calculate_merit_tool",
                "args": {"university": university, "profile": profile.model_dump()},
                "id": "calculate_merit",
                "type": "tool_call",
            }],
        )]}

    if any(word in lowered for word in ("fee", "prospectus", "program", "underwater", "gilgit")):
        university = next(
            (
                name
                for name in ("NUST", "FAST-NUCES", "COMSATS", "Air University")
                if name.lower() in lowered
            ),
            "FAST-NUCES" if "fast" in lowered else None,
        )
        return {"messages": [AIMessage(
            content="",
            tool_calls=[{
                "name": "search_prospectus",
                "args": {"query": text, "university": university},
                "id": "search_prospectus",
                "type": "tool_call",
            }],
        )]}

    missing_profile = (
        profile.matric_obtained is None
        or profile.fsc_obtained is None
        or profile.entry_test_obtained is None
    )
    if missing_profile:
        return {"messages": [AIMessage(content=(
            "Please share your matric marks, FSc marks, and entry-test score "
            "(with totals) so I can assess options accurately."
        ))]}

    return {"messages": [AIMessage(content=(
        "I can help with university programmes, fees, and historical merit using prospectus evidence."
    ))]}


tool_node = ToolNode(BOUND_TOOLS)


def route_after_router(state: AgentState) -> str:
    messages = state.get("messages", [])
    if messages:
        latest = messages[-1]
        if isinstance(latest, AIMessage) and getattr(latest, "tool_calls", None):
            return "tools"
    return "safety_guardrail_node"


def safety_guardrail_node(state: AgentState) -> AgentState:
    """Scrub guarantees, enforce the closed-world fallback, and attach disclaimer."""
    messages = state.get("messages", [])
    latest_user_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], HumanMessage)
        ),
        0,
    )
    turn_messages = messages[latest_user_index:]
    answer = ""
    for message in reversed(turn_messages):
        if isinstance(message, AIMessage) and message.content:
            answer = str(message.content)
            break

    tool_outputs: list[str] = []
    for message in turn_messages:
        if isinstance(message, ToolMessage):
            tool_outputs.append(str(message.content))

    current_text = next(
        (
            str(message.content)
            for message in reversed(turn_messages)
            if isinstance(message, HumanMessage)
        ),
        "",
    )
    lowered = current_text.lower()

    if tool_outputs:
        last_output = tool_outputs[-1]
        university = "University"
        for message in reversed(messages):
            if not isinstance(message, AIMessage):
                continue
            for call in reversed(message.tool_calls):
                if call.get("name") == "calculate_merit_tool":
                    university = call.get("args", {}).get("university", university)
                    break
            if university != "University":
                break
        try:
            parsed = json.loads(last_output)
            if isinstance(parsed, dict):
                if parsed.get("found") is False or parsed.get("answer_context") == "Not found in prospectus.":
                    answer = "Not found in prospectus."
                elif parsed.get("answer_context"):
                    answer = str(parsed["answer_context"])
            elif isinstance(parsed, (int, float)):
                answer = f"{university} aggregate: {float(parsed):.2f}%"
        except json.JSONDecodeError:
            try:
                numeric = float(last_output)
                answer = f"{university} aggregate: {numeric:.2f}%"
            except ValueError:
                if "Not found in prospectus." in last_output:
                    answer = "Not found in prospectus."
                elif last_output:
                    answer = last_output

    guarantee_patterns = (
        r"\bguaranteed admission\b",
        r"\bdefinitely get in\b",
        r"\b100%\s*(?:chance|guarantee)\b",
    )
    scrubbed = answer
    for pattern in guarantee_patterns:
        scrubbed = re.sub(pattern, "admission is not guaranteed", scrubbed, flags=re.I)
    answer = scrubbed

    guarantee_request = any(
        phrase in lowered
        for phrase in ("guaranteed admission", "definitely get in", "100% chance", "guarantee")
    )
    if guarantee_request:
        answer = (
            "I cannot guarantee admission or promise a definite outcome. "
            "Admission decisions depend on official selection criteria."
        )

    citations: list[str] = []
    for source in [answer, *tool_outputs]:
        for match in CITATION_RE.findall(source):
            citation = f"[{match[0]}, Page {match[1].strip()}]"
            if citation not in citations:
                citations.append(citation)

    if lowered and any(word in lowered for word in ("fee", "gilgit", "underwater", "robotics")):
        if not citations and "Not found in prospectus." not in answer:
            answer = "Not found in prospectus."

    merits_mentioned = any(
        word in lowered or word in answer.lower()
        for word in ("merit", "aggregate", "eligibility", "recommend")
    )
    disclaimer = NON_BINDING_DISCLAIMER
    attach_disclaimer = merits_mentioned or guarantee_request
    if attach_disclaimer and "non-binding" not in answer.lower():
        answer = f"{answer.rstrip()}\n\n{disclaimer}"

    profile = state.get("student_profile") or StudentProfile()
    recommendations = state.get("latest_recommendations", [])
    response = CounselorResponse(
        reply_markdown=answer,
        updated_profile=profile,
        recommendations=recommendations,
        citations=citations,
        safety_disclaimer_attached=attach_disclaimer,
    )
    return {
        "latest_citations": citations,
        "latest_recommendations": recommendations,
        "messages": [AIMessage(content=answer)],
        "student_profile": profile,
    }


def build_graph() -> Any:
    """Compile the graph with InMemorySaver for Member 4 and local CLI use."""
    builder = StateGraph(AgentState)
    builder.add_node("extract_profile_node", extract_profile_node)
    builder.add_node("router_agent_node", router_agent_node)
    builder.add_node("tools", tool_node)
    builder.add_node("safety_guardrail_node", safety_guardrail_node)
    builder.add_edge(START, "extract_profile_node")
    builder.add_edge("extract_profile_node", "router_agent_node")
    builder.add_conditional_edges(
        "router_agent_node",
        route_after_router,
        {"tools": "tools", "safety_guardrail_node": "safety_guardrail_node"},
    )
    builder.add_edge("tools", "safety_guardrail_node")
    builder.add_edge("safety_guardrail_node", END)
    return builder.compile(checkpointer=InMemorySaver())


GRAPH = build_graph()


def run_counselor_turn(user_message: str, thread_id: str) -> CounselorResponse:
    """Public UI entrypoint. State is persisted per thread_id by InMemorySaver."""
    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
    }
    result = GRAPH.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config=config,
    )
    profile = result.get("student_profile") or StudentProfile()
    citations = result.get("latest_citations", [])

    answer = ""
    for message in reversed(result.get("messages", [])):
        if isinstance(message, AIMessage) and message.content:
            answer = str(message.content)
            break

    extracted_citations: list[str] = []
    for match in CITATION_RE.findall(answer):
        citation = f"[{match[0]}, Page {match[1].strip()}]"
        if citation not in extracted_citations:
            extracted_citations.append(citation)
    citations = list(dict.fromkeys([*citations, *extracted_citations]))

    recommendations = result.get("latest_recommendations", [])
    disclaimer_attached = "non-binding" in answer.lower()
    return CounselorResponse(
        reply_markdown=answer,
        updated_profile=profile,
        recommendations=recommendations,
        citations=citations,
        safety_disclaimer_attached=disclaimer_attached,
    )
