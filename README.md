# AdmitGuide: university admissions counselling agent

AdmitGuide answers admissions questions for **NUST**, **FAST-NUCES**, **COMSATS** and **Air University** from their own documents. It quotes fees and eligibility rules with the page they come from, calculates aggregates with fixed formulas, and lists programme options that were checked against the PDFs. When the documents do not answer a question, it says exactly `Not found in prospectus.`

It gives guidance only. It never promises admission.

## Architecture

```mermaid
flowchart TD
  subgraph Build["Once: build the index"]
    PDF[PDFs in data/raw_pdfs] --> INGEST[src/ingest.py]
    INGEST --> DB[(ChromaDB in ./chroma_db)]
  end
  UI[Streamlit: src/app.py] --> PROFILE
  subgraph Graph["Every message: LangGraph in src/agent.py"]
    PROFILE[Read marks and preferences] --> ROUTER{Router}
    ROUTER -->|safety, aggregate, saved details| GUARD
    ROUTER -->|programme options| REC[Verified catalogue and filters]
    ROUTER -->|prospectus question| TOOL[Search the prospectus]
    TOOL --> SUMMARY[LLM summary, non-sensitive questions only]
    SUMMARY --> GUARD[Grounding and safety check]
    REC --> GUARD
  end
  DB --> TOOL
  GUARD --> UI
```

| File | What it does |
|---|---|
| `src/ingest.py` | Reads the PDFs page by page, splits them into chunks and builds the index |
| `src/retriever.py` | Finds passages with cosine similarity of at least 0.72 that are about the subject asked |
| `src/evidence.py` | Picks the exact text that answers a fee, eligibility or merit question, or nothing |
| `src/request_filters.py` | Corrects common misspellings; reads universities, fields and cities from a message |
| `src/catalog.py` | Programme catalogue; every entry is checked against its cited PDF page when the app starts |
| `src/tools.py` | Merit formulas and ranking rules (no LLM) |
| `src/agent.py` | LangGraph workflow, LLM providers, session memory and the answer status |
| `src/presentation.py`, `src/app.py` | Programme cards and the Streamlit interface |
| `src/safety.py` | Detects requests for, and promises of, guaranteed admission |
| `src/schemas.py` | Pydantic models shared by all parts |
| `src/demo_ranking.py` | Synthetic ranking demonstration (see below) |

### What happens to a message

1. Common misspellings of admissions words are corrected ("agreegate" becomes "aggregate"). Marks and preferences are saved for the session.
2. The router sends the message down one path:
   - Safety replies, aggregates and saved details are answered by code.
   - Programme requests use the verified catalogue. University, field and city filters are applied together.
   - Questions that name a university and an admissions topic go straight to the prospectus search. Other messages are routed by the LLM, or searched directly when no LLM is available.
3. If a search finds nothing, the LLM may reword the query once. The result must still be about the original question.
4. The answer depends on the topic:
   - Fees, eligibility and merit: exact document text, with table headings, units and conditions. If no retrieved text states the fact, the answer is the fallback. The LLM never words these answers.
   - Other questions: an LLM summary, used only if every sentence is cited and every number appears in the cited passage. If the LLM says the passages hold no answer, the answer is the fallback.

### Answer status

Each answer carries two labels, because an LLM call for routing does not mean the LLM wrote the answer.

| Label | Examples |
|---|---|
| Who wrote the answer | `Final answer: exact document quotes (no LLM wording)`, `Final answer: LLM summary, checked against the cited passages`, `Final answer: deterministic calculation` |
| Which LLM calls were made | `LLM calls: routing by Groq (openai/gpt-oss-120b)`, `Local fallback for summary: Groq failed (...)`, `No LLM call this turn` |

### Cities in programme requests

- "Recommend programmes in Islamabad" shows only programmes with a verified Islamabad campus.
- "Recommend programmes outside Islamabad" shows only programmes with a verified campus elsewhere.
- "Recommend programmes in Murree" lists nothing, because no document confirms a campus there. The answer says so and asks for a known city or field.
- "I prefer Islamabad" lists Islamabad first and labels the rest as alternatives.
- If nothing matches, the answer says what the catalogue holds and that this is a limit of the collected documents.

### Merit formulas

| University | Matric | FSc | Entry test |
|---|---|---|---|
| NUST | 10% | 15% | 75% (NET) |
| FAST-NUCES | 10% | 40% | 50% (NU test) |
| COMSATS | 10% | 40% | 50% (NTS-NAT) |
| Air University | 15% | 35% | 50% (AU CBT) |

These are the project's formulas, not official ones. If you do not name a university, the saved entry test decides which formula is used, and the answer says so.

## Windows setup

You need Python 3.11 or later (tested with 3.12.10). Run these commands in PowerShell from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
Copy-Item .env.example .env
```

The embedding model takes about 130 MB. If the C drive is short of space, set `HF_HOME` in `.env` before the first ingestion, for example `HF_HOME=D:\hf_cache`.

## Build the index

Put the PDFs in `data/raw_pdfs/`, named `UNIVERSITY_Type_Year.pdf` (for example `NUST_Fees_2026.pdf`). The eight project PDFs are already there. Then run:

```powershell
.\.venv\Scripts\python.exe -m src.ingest
```

The first run downloads the embedding model `BAAI/bge-small-en-v1.5`. Later runs need no internet. The new index replaces the old one only after every chunk is stored, so a failed run keeps the previous index and a repeated run adds no duplicates. The current index has 148 chunks.

## Run the app

### Offline (no API key needed)

```powershell
$env:ADMITGUIDE_OFFLINE = "1"
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

Quotes, aggregates, programme options and safety replies all work offline. Questions that would get an LLM summary get exact quotes instead.

### Live (Groq)

Put your key in `.env` as `GROQ_API_KEY`, then run:

```powershell
$env:ADMITGUIDE_OFFLINE = "0"
$env:ADMITGUIDE_LLM_PROVIDERS = "groq"
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

The app opens at http://localhost:8501.

## Environment variables

Set these in `.env` or in the terminal. Terminal values win. Never commit `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY` | empty | Keys for live LLM calls; one is enough |
| `ADMITGUIDE_LLM_PROVIDERS` | `groq,gemini,openai` | Which configured providers are tried, in order |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model |
| `ADMITGUIDE_OFFLINE` | `0` | `1` turns every LLM provider off |
| `HF_HOME` | not set | Folder for the embedding model cache; do not set it to an empty value |
| `HF_HUB_OFFLINE` | not set | `1` uses only the cached embedding model |
| `ADMITGUIDE_TRACING` | `0` | `1` turns on LangSmith tracing, if a LangSmith key is set |
| `LANGSMITH_API_KEY` | empty | LangSmith key; does nothing while tracing is off |
| `ADMITGUIDE_LIVE_LLM` | not set | `1` enables the live smoke test |
| `ADMITGUIDE_LIVE_PROVIDER` | `Groq` | Provider used by the live smoke test |

## Tests

```powershell
# Offline unit and integration tests. Network access is blocked and API keys are ignored.
.\.venv\Scripts\python.exe -m pytest tests -q

# Official evaluation suite, offline.
$env:ADMITGUIDE_OFFLINE = "1"
.\.venv\Scripts\python.exe -m tests.eval_suite

# Live smoke test: three questions, one provider.
$env:ADMITGUIDE_OFFLINE = "0"
$env:ADMITGUIDE_LIVE_LLM = "1"
.\.venv\Scripts\python.exe -m pytest tests/test_live_llm.py -s -k execution_path
Remove-Item Env:ADMITGUIDE_LIVE_LLM
```

### Results on 19 December 2026

| Check | Result |
|---|---|
| Offline tests | 678 passed, 5 live tests skipped |
| Evaluation suite, offline | 17 of 20 passed |
| Live smoke test, Groq | 3 of 3 passed |

The evaluation and the live test ran once, before the last fixes to unknown cities, "outside" filters and fee columns. The offline tests ran after them.

The three evaluation failures are prospectus questions that returned the fallback:

| Case | Reason |
|---|---|
| rag-3, COMSATS NTS-NAT | The best COMSATS passage scores 0.708 for this wording, below the 0.72 threshold. "What is the COMSATS NTS NAT test requirement?" is answered. |
| rag-4, Air University CBT | No Air University document in the collection mentions the CBT. |
| rag-5, "the retrieved eligibility passage" | The question names no university, programme or test, and the best passage scores 0.712. It asks for the fallback in that case and gets it, but the check expects a citation. |

In the live test, the fee and eligibility answers were exact quotes with no LLM call. The question about how long a NET result stays valid was answered by a Groq summary.

## Real programmes and the synthetic demonstration

| | Programme options (chat and "Programme options" tab) | "Ranking demo (synthetic data)" tab |
|---|---|---|
| Source | 11 programmes checked against cited PDF pages | Invented programmes, fees and closing merits |
| Chance tier | Always "Unassessed" | High Chance, Borderline or Reach |
| Purpose | Counselling | Shows how the ranking rules work |

Real options have no tier because none of the collected documents publishes a historical closing merit. The agent never reads the synthetic data.

`seed_mock_db.py` writes sample text to a separate collection, `admitguide_mock`. The app does not use it.

## Known limitations

- The catalogue is small: NUST 2 programmes, FAST-NUCES 4, COMSATS 1 and Air University 4. The PDFs mention more programmes than this.
- The FAST documents do not say which campus offers each programme, so city filters leave FAST out and the answer says so.
- The Air University fee page is for the Karachi campus. Its fees are never used for Islamabad, so Islamabad fee questions return the fallback.
- No fee is shown for COMSATS BS (CS), because the programme names in the fee schedule could not be read reliably.
- Fees stay in the unit the document uses (per credit hour or per semester). They are not converted to a yearly amount, so budget fit is usually "Unknown".
- The NUST prospectus is the 2025 edition; the NUST fee page is for 2026-27.
- Retrieval depends on wording. A relevant page that scores below 0.72 is not used.
- Session memory is kept in RAM and is lost when the app restarts.
- Groq's free tier limits tokens per minute. When a call fails, the app answers locally and the status label says so.

## Team

| Member | Original area |
|---|---|
| imahnoorr | Ingestion, retrieval and source PDFs |
| JunaidAliAU | Merit tools; integration, testing and demo |
| Sibghatullah-pk | LangGraph agent |
| NOORULAIN924 | Streamlit interface and evaluation suite |
