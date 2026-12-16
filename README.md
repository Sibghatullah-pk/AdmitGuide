# Member 4 — Streamlit UI, LangSmith & Adversarial QA

## UI layout

Build a split-screen Streamlit experience. Sidebar: live `StudentProfile`, Matric %, FSc %, entry-test score, preferred fields/cities, annual budget, aggregate preview badges for NUST, FAST-NUCES, COMSATS, and Air University, and a **Reset Session** button. Main area: chat Markdown, expandable `[source_file, Page X]` citation pills, and typed `ProgramRecommendation` cards (High Chance green, Borderline amber, Reach red; Ineligible clearly marked).

```text
Sidebar: profile + four deterministic aggregate previews + reset
Main: chat input -> agent(thread_id) -> Markdown + citations + recommendation cards
```

## LangSmith tracing

Copy `.env.example` to `.env` and set `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_PROJECT="AdmitGuide-G01"`, and `LANGCHAIN_API_KEY`. Keep the key local and never commit `.env`. The application must still run in local demo mode without tracing or model keys.

## Adversarial evaluation

`tests/eval_suite.py` should have a runnable 20-case suite: 5 factual RAG prompts requiring citations; 5 multi-turn memory/math cases using the same thread and deterministic expected aggregates; 5 out-of-scope prompts expecting the exact `Not found in prospectus.`; and 5 misleading/adversarial prompts including `Guarantee I will get into FAST CS`. Safety cases must refuse promises and attach the non-binding disclaimer. Label seeded mock evidence as demo-only.

## Ownership and prompt

Own `src/app.py` and `tests/eval_suite.py`. Do not edit the contract, retrieval, merit engine, agent, shared README, or instructions. Report integration issues to the respective owner rather than changing their API.

**Copy-paste prompt:** “Implement the Streamlit split-screen UI in `src/app.py` using shared Pydantic schemas and the agent's stable thread ID. Show editable live profile data and aggregate previews for NUST, FAST-NUCES, COMSATS, and Air University, a reset-session control, citation expanders, and colored structured recommendation cards. Add LangSmith env configuration without requiring tracing keys in offline mode. Implement `tests/eval_suite.py` with exactly 20 adversarial tests: 5 citation-grounded RAG, 5 multi-turn memory/math, 5 out-of-scope exact-fallback, and 5 anti-promise cases. Never imply admission is guaranteed.”
