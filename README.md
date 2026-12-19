# AdmitGuide: university admissions counselling agent

AdmitGuide answers admissions questions for **NUST**, **FAST-NUCES**, **COMSATS** and **Air University** from their own documents and web pages. It covers programmes by campus, fees, eligibility, dates, entry tests, merit formulas, scholarships and published closing merits. It also calculates aggregates and lists programme options. Every fact links to its official source. When the sources do not answer a question, it says exactly `Not found in prospectus.`

It gives guidance only. It never promises admission.

## Architecture

```mermaid
flowchart TD
  subgraph Build["By hand: collect and index"]
    WEB[Official pages] -->|src/refresh_sources.py| DOCS[PDFs and dated page copies in data/raw_pdfs]
    DOCS --> FACTS[data/official_facts.json]
    DOCS -->|src/ingest.py| DB[(ChromaDB in ./chroma_db)]
  end
  UI[Streamlit: src/app.py] --> PROFILE
  subgraph Graph["Every message: LangGraph in src/agent.py"]
    PROFILE[Read marks and preferences] --> ROUTER{Router}
    ROUTER -->|safety, aggregate, saved details| GUARD
    ROUTER -->|fee, date, eligibility and similar| ANSWER[Answer from verified facts]
    ROUTER -->|programme options| REC[Verified catalogue and filters]
    ROUTER -->|anything else| TOOL[Search the documents]
    TOOL --> SUMMARY[LLM summary, non-sensitive questions only]
    SUMMARY --> GUARD[Grounding and safety check]
    ANSWER --> GUARD
    REC --> GUARD
  end
  FACTS --> ANSWER
  FACTS --> REC
  DB --> TOOL
  GUARD --> UI
```

The app never fetches a website during a conversation.

| File | What it does |
|---|---|
| `src/sources.py`, `data/sources.json` | The list of 39 sources: original address, edition, campus, retrieval date and content hash |
| `src/facts.py`, `data/official_facts.json` | 266 structured facts; each one is checked against its stored source before use |
| `src/answers.py` | Writes short answers from the facts (no LLM) |
| `src/refresh_sources.py` | Checks the stored page copies against the websites, when you run it |
| `src/ingest.py` | Reads the PDFs and page copies, splits them into chunks and builds the index |
| `src/retriever.py` | Finds passages with cosine similarity of at least 0.72 that are about the subject asked |
| `src/evidence.py` | Picks the exact text that answers a question the facts do not cover, or nothing |
| `src/request_filters.py` | Corrects common misspellings; reads universities, fields and cities from a message |
| `src/catalog.py` | Programme catalogue, built from the verified facts |
| `src/tools.py` | Merit formulas and ranking rules (no LLM) |
| `src/agent.py` | LangGraph workflow, LLM providers and session memory |
| `src/presentation.py`, `src/app.py` | Programme cards and the Streamlit interface |
| `src/safety.py` | Detects requests for, and promises of, guaranteed admission |
| `src/schemas.py` | Pydantic models shared by all parts |
| `src/demo_ranking.py` | Synthetic ranking demonstration (see below) |

### What happens to a message

1. Common misspellings of admissions words are corrected ("agreegate" becomes "aggregate"). Marks and preferences are saved for the session.
2. Safety replies, aggregates and saved details are answered by code.
3. Questions about fees, dates, eligibility, tests, formulas, scholarships, closing merits and programme lists are answered from the verified facts. If no university is named, the app asks which one.
4. Programme requests use the verified catalogue. University, field and city filters are applied together, and at most six options are listed in the text.
5. Everything else goes to the document search. Fees, eligibility and merit found this way are shown as exact document text. Other questions get an LLM summary, used only if every sentence is cited and every number appears in the cited passage.
6. If nothing answers the question, the reply is the fallback plus a link to the official admissions page.

A short follow-up such as "What about FAST?" repeats the last question for the new university.

### What the student sees

The answer comes first, followed by short source links. Full quotations are in a closed "Evidence" section. Set `ADMITGUIDE_DEBUG=1` to also show who wrote the answer and which LLM calls were made.

### Cities in programme requests

- "Recommend programmes in Islamabad" shows only programmes with a verified Islamabad campus.
- "Recommend programmes outside Islamabad" shows only programmes with a verified campus elsewhere.
- "Recommend programmes in Murree" lists nothing, because no document confirms a campus there. The answer says so and asks for a known city or field.
- "I prefer Islamabad" lists Islamabad first and labels the rest as alternatives.
- A programme whose source does not state a campus is left out of a city request, and the answer says how many were left out.

### How a campus is established

- Stated: a source prints the campus, such as the Islamabad Campus programme list of Air University.
- Inferred: the page prints no campus but belongs to the website of that campus. The Air University fee page is an example: the university's menu opens www.au.edu.pk for its two Islamabad campuses, and the Kamra, Multan, Kharian, Karachi and Bahu campuses have their own sites and fee pages. The Evidence section labels this "Campus basis (inferred)".
- Not covered: if you name a campus without its own figures, the answer says so first and shows another campus's figures as reference only.

### Eligibility questions

The app compares your marks with the published minimums. Marks in the question are combined with saved marks. Percentages outside 0 to 100 are rejected, an entry-test score is never used as FSc marks, and a missing mark is asked for before any "Yes".

You can give Matric, FSc or FSc Part-I as a percentage ("65% in FSc Part 1"). A percentage is used for the minimum-marks check and carried to the next question, but not saved in your profile. An aggregate needs the marks and total printed on your result; the app never assumes a total.

### Merit formulas

| University | Programmes | Matric | FSc | Entry test |
|---|---|---|---|---|
| NUST | all | 10% | 15% | 75% (NET) |
| FAST-NUCES | computing, business | 10% | 40% | 50% (NU test) |
| FAST-NUCES | engineering | 17% | 50% | 33% (NU test) |
| COMSATS | all | 10% | 40% | 50% (NTS-NAT) |
| Air University | non-engineering | 15% | 35% | 50% (AU CBT) |
| Air University | engineering | 10% | 50% | 40% (AU CBT) |

These weights are published by the universities, and the answers cite the page. If a university has two formulas and you do not name a programme, the answer shows both results and asks which programme you mean. NUST and FAST accept FSc Part-I marks while Part-II is awaited. Air University lets students register after Part-I but does not say how those marks count, so that aggregate is marked provisional. If you do not name a university, the saved entry test decides which formula is used, and the answer says so.

## Windows setup

You need Python 3.11 or later (tested with 3.12.10). Run these commands in PowerShell from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
Copy-Item .env.example .env
```

The embedding model takes about 130 MB. If the C drive is short of space, set `HF_HOME` in `.env` before the first ingestion, for example `HF_HOME=D:\hf_cache`.

## Build the index

Put the PDFs in `data/raw_pdfs/`, named `UNIVERSITY_Type_Year.pdf` (for example `NUST_Fees_2026.pdf`). The project's 14 PDFs and 25 text copies are already there. Every page copy (`.txt`) must be listed in `data/sources.json`. Then run:

```powershell
.\.venv\Scripts\python.exe -m src.ingest
```

The first run downloads the embedding model `BAAI/bge-small-en-v1.5`. Later runs need no internet. The new index replaces the old one only after every chunk is stored, so a failed run keeps the previous index and a repeated run adds no duplicates. The index is not in Git, so build it once after cloning. With the 39 files above it has 272 chunks.

## Refresh the official sources

The facts were collected on 19 December 2026. Fees and dates change, so check them before each admission cycle:

```powershell
.\.venv\Scripts\python.exe -m src.refresh_sources           # report which pages changed
.\.venv\Scripts\python.exe -m src.refresh_sources --apply   # also store changes that pass the checks
```

The command fetches only the addresses in `data/sources.json` and respects each site's `robots.txt`. A changed page is stored only if every fact that cites it is still found in it. Otherwise the new text goes to `data/refresh_review/`; read it and correct `data/official_facts.json`. Run `python -m src.ingest` after any change.

The COMSATS site does not allow automated AI clients. Save its pages from a browser instead.

## Run the app

### Offline (no API key needed)

```powershell
$env:ADMITGUIDE_OFFLINE = "1"
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

Answers from the verified facts, aggregates, programme options and safety replies all work offline. Questions that would get an LLM summary get exact quotes instead.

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
| `ADMITGUIDE_DEBUG` | `0` | `1` shows the answer source and LLM calls under each answer |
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
| Offline tests | 759 passed, 5 skipped |
| Evaluation suite, offline | 19 of 20 (rag-5 fails) |
| Live smoke test, Groq | 3 of 3 passed; the NET question gets a Groq summary, the other two need no LLM |

The evaluation failure is rag-5, "the retrieved eligibility passage". The question names no university, programme or test. It asks for the fallback in that case and gets it, but the check expects a citation.

## Real programmes and the synthetic demonstration

| | Programme options (chat and "Programme options" tab) | "Ranking demo (synthetic data)" tab |
|---|---|---|
| Source | 113 programme entries checked against official sources | Invented programmes, fees and closing merits |
| Chance tier | None; published closing merits are shown as past information | High Chance, Borderline or Reach |
| Purpose | Counselling | Shows how the ranking rules work |

A real option is ranked only when its source gives a final closing merit and the entry test behind it. No collected list does. The COMSATS Islamabad list (Spring 2025) is final but names no entry test, merit formula or score scale, and the COMSATS prospectus allows either an earlier NTS score or a later entrance test. The Air University list (Fall 2026) is only the first merit list. The agent never reads the synthetic data.

`seed_mock_db.py` writes sample text to a separate collection, `admitguide_mock`. The app does not use it.

## Known limitations

- Facts are only as current as the last refresh (19 December 2026).
- The Islamabad campus of the Air University fee page and first merit list is inferred from the website structure, not printed on them. The same applies to 7 Air University programmes.
- Fees and closing merits of the Air University campuses in Multan, Kamra, Kharian and Shorkot (Bahu) have not been collected, although those campuses have their own websites.
- The NUST list also names BS Physics, BS Chemistry, BS Agriculture and Bachelor of Industrial Design, which are not in the catalogue yet.
- COMSATS fees are available for Islamabad only. The fee page gives the amount in the admission bill and does not say "per semester".
- Missing from the collected sources: NUST closing percentages, FAST closing merits and 2027 dates, and COMSATS test subjects.
- Questions about hostels, required documents, seats and refunds go to the document search and often get the fallback.
- Fees stay in the unit the document uses (per credit hour or per semester). They are not converted to a yearly amount, so budget fit is usually "Unknown".
- The COMSATS prospectus is the 2025-26 edition; the NUST brochure is from November 2024.
- Questions in wording the fact answers do not recognise go to the document search, where a relevant page that scores below 0.72 is not used.
- Session memory is kept in RAM and is lost when the app restarts.
- Groq's free tier limits tokens per minute. When a call fails, the app answers locally.

## Team

| Member | Original area |
|---|---|
| imahnoorr | Ingestion, retrieval and source PDFs |
| JunaidAliAU | Merit tools; integration, testing and demo |
| Sibghatullah-pk | LangGraph agent |
| NOORULAIN924 | Streamlit interface and evaluation suite |
