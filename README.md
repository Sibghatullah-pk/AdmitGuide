# Sibghatullah — LangGraph Orchestration, Memory & Guardrails

## State machine and workflow

```text
User Message
  -> extract_profile_node (structured update to StudentProfile)
  -> router_agent_node (model routes to search_prospectus / merit tools)
  -> tool_node
  -> safety_guardrail_node (closed-world citation, exact fallback, no promises)
  -> CounselorResponse
```

Implement a LangGraph `StateGraph` with a typed state carrying messages, `StudentProfile`, citations, recommendations, and final response. Compile with in-memory `MemorySaver` (`InMemorySaver` where required by installed LangGraph version) and pass a stable `thread_id` in config on every turn. This requires no external PostgreSQL or Redis. Reset by creating a new thread ID.

## Memory and safety

Update the profile only from user-provided information and use structured Pydantic output. Do not infer marks or preferences. The model routes calls; `src/tools.py` alone calculates merit. Every factual answer needs `[source_file, Page X]` evidence. If retrieval context is missing or similarity is below 0.72, emit exactly `Not found in prospectus.` Never promise or guarantee admission. Append a non-binding advisory disclaimer on eligibility. Do not turn demo chunks into official claims.

## Mock integration and boundaries

Import `search_prospectus` from `src.retriever` and tools from `src.tools` with narrow `try/except ImportError` fallbacks so the state graph can be exercised before the other feature branches merge. Do not hide runtime/configuration errors with broad exception handling. Own only `src/agent.py`; do not alter schemas, tools, retriever, UI, or shared instructions.

**Copy-paste prompt:** “Implement `src/agent.py` as a typed LangGraph StateGraph with `extract_profile_node`, `router_agent_node`, `tool_node`, and `safety_guardrail_node`. Use structured `StudentProfile` updates and an in-memory `MemorySaver` checkpoint keyed by `thread_id`; avoid Postgres/Redis. Import retriever and merit tools with narrow `ImportError` fallbacks for pre-merge testing. Merit must call deterministic tools, retrieval must be cited, unsupported/missing context must be exactly `Not found in prospectus.`, and every eligibility response must refuse admission guarantees and append a non-binding disclaimer. Return `CounselorResponse` and add tests for memory, grounding, and safety.”
