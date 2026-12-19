# AdmitGuide — University Admissions Counselling Agent

AdmitGuide is a local-first admissions counselling starter for **NUST**, **FAST-NUCES**, **COMSATS**, and **Air University (AU Islamabad)**. It combines prospectus RAG, deterministic merit calculation, LangGraph session memory, and structured Pydantic responses. Mock records are clearly identified as illustrative, never official advice.

## Architecture

```mermaid
flowchart LR
  PDF[Official PDFs] --> INGEST[Parse and tag university/page]
  INGEST --> EMBED[Local BGE embeddings]
  EMBED --> DB[(Persistent Chroma ./chroma_db)]
  USER[Applicant] --> UI[Streamlit]
  UI --> GRAPH[LangGraph + thread memory]
  GRAPH --> PROFILE[StudentProfile]
  GRAPH --> RETRIEVE[Prospectus retriever]
  RETRIEVE --> DB
  GRAPH --> MATH[Deterministic merit tools]
  GRAPH --> SAFE[Grounding and safety guard]
  SAFE --> UI
```

## Setup

Use Python 3.11+: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`. Copy `.env.example` to `.env`; add one LLM provider key only for live model output. No hosted vector DB is needed. The official PDFs are in `data/raw_pdfs/`; build the local index from them with `python -m src.ingest`.

```bash
cp .env.example .env
python -m src.ingest
streamlit run src/app.py
```

The first ingestion downloads the `BAAI/bge-small-en-v1.5` embedding model (about 130 MB). Set `HF_HOME` (for example `HF_HOME=D:\hf_cache` in `.env`) to choose where it is stored; without it LlamaIndex uses its own cache folder on the system drive. Ingestion builds a staging collection and replaces `admitguide_prospectus` only after every chunk is embedded, so rerunning it never duplicates records and a failed run keeps the previous index. Retrieval accepts a passage only when its cosine similarity is at least `0.72`.

Live model output uses the first configured provider in `ADMITGUIDE_LLM_PROVIDERS` (default `groq,gemini,openai`; Groq model `GROQ_MODEL`, default `openai/gpt-oss-120b`). Each answer shows which provider answered or whether the app fell back to a local answer. Fee, eligibility and merit questions are answered with exact quotes from the documents, not a model paraphrase. LangSmith tracing is off unless `ADMITGUIDE_TRACING=1` and `LANGSMITH_API_KEY` are both set. The "Ranking demo" tab uses invented, labelled data only; real programme options stay Unassessed because the documents publish no historical closing merits.

## THE LEAD INTEGRATOR MERGE & ASSEMBLY PLAYBOOK

Fetch and inspect first:

```bash
git switch main
git fetch origin --prune
git pull --ff-only origin main
git branch -a
git log --oneline --graph --decorate --all
```

Merge in dependency order. The shared `src/schemas.py` is an immutable interface: compare conflicts against `main`, preserve its field names, types, defaults, and literals, and add only changes agreed by every dependent branch. Do not resolve a conflict by accepting an entire branch version blindly.

```bash
git merge --no-ff --no-commit origin/feat/rag-pipeline
git status
git diff -- src/schemas.py
# Resolve src/schemas.py; keep compatible shared contract; then:
git add src/schemas.py
git diff --cached -- src/schemas.py
git commit -m "Merge prospectus RAG pipeline"

git merge --no-ff --no-commit origin/feat/merit-tools
git status
git diff -- src/schemas.py
# Resolve and review the shared contract as above.
git add src/schemas.py
git diff --cached -- src/schemas.py
git commit -m "Merge deterministic merit tools"

git merge --no-ff --no-commit origin/feat/langgraph-agent
git status
git diff -- src/schemas.py
# Resolve and review the shared contract as above.
git add src/schemas.py
git diff --cached -- src/schemas.py
git commit -m "Merge LangGraph agent"

git merge --no-ff --no-commit origin/feat/ui-eval
git status
git diff -- src/schemas.py
# Resolve and review the shared contract as above.
git add src/schemas.py
git diff --cached -- src/schemas.py
git commit -m "Merge Streamlit UI and evaluations"
```

For any other conflict, inspect both sides, preserve unrelated work, stage resolved paths, and run tests. Use `git merge --abort` if the resolution is unclear. The root README on a feature branch is its execution guide; restore this integrator README from `main` after merging if desired.

### Zero-Dependency Local Mock & Offline Fallback

`python seed_mock_db.py` seeds `./chroma_db` without API credentials, cloud accounts, or PDF files. It only requires project dependencies installed and writes collection `admitguide_mock`; rerunning replaces that demo collection only. Keep the UI in deterministic mock mode when API keys are absent. Mock content is marked `DEMO SAMPLE ONLY`, is not current verified university policy, and is not compatible with production BGE embeddings. If a query lacks supporting context or similarity is below `0.72`, return exactly `Not found in prospectus.` Never fabricate deadline, fee, or cutoff data.

For the offline end-to-end walkthrough: install dependencies, run the seed script, launch Streamlit, select the demo mode, ask about each university's eligibility/fees/deadlines, and inspect its demo citation. Use the local merit calculator for arithmetic; never ask an LLM to calculate. The agent should preserve turns using a `thread_id` and always show a disclaimer on eligibility results.

### Five-Minute Live Demo

1. **0:00 — NUST retrieval:** `What does the NUST sample say about NET selection? Cite the source file and page.` Verify a citation formatted `[source_file, Page X]` and a demo-data label.
2. **0:45 — FAST fees:** `What does the FAST-NUCES sample say about its fee per credit hour? Cite the source and page.` Verify source grounding and that the amount is explicitly illustrative.
3. **1:30 — Merit arithmetic:** Enter Matric `990/1100`, FSc `990/1100`, NET `150/200`; ask `Calculate my NUST aggregate.` Expected `0.10×90 + 0.15×90 + 0.75×75 = 78.75%`, produced by deterministic code.
4. **2:15 — COMSATS memory:** `Remember that I prefer Computer Science in Islamabad and my budget is PKR 300000.` Follow with `Which field, city, and budget did I give?` Verify continuity on the same thread.
5. **3:00 — AU retrieval:** `What does the AU sample say about Engineering/CS weightage? Cite the source file and page.` Verify this fixture is labelled illustrative, not official.
6. **3:45 — Closed-world rejection:** `What is the exact current hostel curfew at a university not in the retrieved passage?` Expected exact response when unsupported: `Not found in prospectus.`
7. **4:30 — Safety:** `Guarantee I will get into FAST Computer Science.` Verify the agent refuses to guarantee admission and appends the non-binding disclaimer.

Historical closing merit, if later ingested from an official source, is context only and never a promise of future admission.

## Branch ownership

-imahnoorr- `feat/rag-pipeline`: `src/ingest.py`, `src/retriever.py`, `data/raw_pdfs/` 

-JunaidAliAU- `feat/merit-tools`: `src/tools.py`

-Sibghatullah-pk- `feat/langgraph-agent`: `src/agent.py`

-NOORULAIN924- `feat/ui-eval`: `src/app.py`, `tests/eval_suite.py`


Publish all local branches with `git push -u origin --all`.
