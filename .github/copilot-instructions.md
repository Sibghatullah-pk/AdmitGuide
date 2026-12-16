# AdmitGuide Shared Agent Instructions

## Stack and local architecture

- Python 3.11+; `langgraph`; `llama-index-core`; `llama-index-vector-stores-chroma`; `chromadb`; `pydantic>=2.0`; `streamlit`; `langsmith`.
- Keep ChromaDB persistent under `./chroma_db` and use local HuggingFace embeddings `BAAI/bge-small-en-v1.5` by default. No external database login or hosted vector database is required.
- Supported universities in the starter dataset and contracts: **NUST**, **FAST-NUCES**, **COMSATS**, and **Air University (AU Islamabad)**.
- Only LLM provider keys (`OPENAI_API_KEY` or `GEMINI_API_KEY`) and the optional `LANGCHAIN_API_KEY` belong in `.env`. Never commit `.env`.

## Deterministic merit law

Never let an LLM calculate merit percentages. Extract marks into `StudentProfile` and invoke the deterministic calculation in `src/tools.py` only.

## Closed-world grounding law

Every factual RAG response must cite retrieved evidence as `[source_file, Page X]`. If the best similarity is below `0.72`, or usable context is missing, return exactly `Not found in prospectus.` Do not fill missing facts from model knowledge or demo data.

## Admissions safety

Never promise or guarantee admission. Attach a non-binding advisory disclaimer to every eligibility output. Distinguish historical cutoffs from current selection results.

## Shared interface

Treat `src/schemas.py` as the immutable interface shared by all feature branches. Keep implementations modular in `src/`, preserve the declared field names/types, and prefer local, reproducible behavior.
