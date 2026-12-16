# Member 1 — Data Engineering & Prospectus RAG

## Ground reality and official data

Own `src/ingest.py`, `src/retriever.py`, and `data/raw_pdfs/`. Download only PDFs from official university domains and preserve the original version/date in a source note. If a direct annual PDF changes, use the official landing page and select the 2026–27/2026 document rather than guessing a URL.

| University | Official prospectus source / download path | Official fees source / download path | Local filename |
|---|---|---|---|
| NUST | [Undergraduate brochure 2026](https://ugadmissions.nust.edu.pk/PublishingImages/UG_Brochure_2026.pdf) | [Undergraduate Financial Matters](https://nust.edu.pk/admissions/fee-structure/undergraduate-financial-matters/) | `NUST_Prospectus_2026.pdf`, `NUST_Fees_2026.pdf` |
| FAST-NUCES | [Official admission portal](https://www.nu.edu.pk/Admissions) — use its prospectus/download area | [Official Peshawar campus fee information](https://pwr.nu.edu.pk/pages/fee-structure) or official campus fee page for applicant's selected campus | `FAST_Prospectus_2026.pdf`, `FAST_Fees_2026.pdf` |
| COMSATS | [Official undergraduate prospectus archive](https://ww2.comsats.edu.pk/ro/Undergraduate.aspx) — download the current UG Prospectus | [Official university fee structure](https://www.comsats.edu.pk/fee-structure.aspx) | `COMSATS_Prospectus_2026.pdf`, `COMSATS_Fees_2026.pdf` |
| Air University (AU Islamabad) | [Official Air University site](https://www.au.edu.pk/) — Admissions → Undergraduate → Prospectus/Downloads | [Official Air University site](https://www.au.edu.pk/) — Admissions/Student Affairs → Fee Structure | `AU_Prospectus_2026.pdf`, `AU_Fees_2026.pdf` |

Save only documents actually published by each institution. Confirm 2026 filenames/version, campus, and effective dates. Do not rename an old PDF to imply that it is a 2026 publication. Keep the university-approved source URL and retrieval date in ingestion metadata or a sidecar manifest.

## Workflow

```text
PDFs -> LlamaIndex SimpleDirectoryReader/MarkdownNodeParser
     -> Metadata tags (university, page_label, source_file)
     -> Local HuggingFace BAAI/bge-small-en-v1.5 embeddings
     -> Persistent local ./chroma_db
     -> search_prospectus() with >= 0.72 cosine similarity cutoff
```

Metadata values for `university` must be one of `NUST`, `FAST-NUCES`, `COMSATS`, `Air University (AU)`. Preserve the source filename and page label for every returned chunk. Never silently treat Chroma cosine distance as similarity: convert distance consistently and test the threshold.

## Export contract

```python
from typing import Optional
from src.schemas import RetrievalResult

def search_prospectus(
    query: str, university: Optional[str] = None
) -> RetrievalResult: ...
```

If context is missing or best similarity is below `0.72`, return `RetrievalResult(found=False, answer_context="Not found in prospectus.", citations=[])`.

## Boundaries and implementation prompt

Touch only the owned files and `data/raw_pdfs/`; do not change `src/schemas.py`, `src/tools.py`, `src/agent.py`, `src/app.py`, root `.github/`, or shared dependencies. Ask before changing the contract.

**Copy-paste prompt:** “Implement original typed ingestion and retrieval in `src/ingest.py` and `src/retriever.py`. Use LlamaIndex directory reading and parsing, local persistent Chroma at `./chroma_db`, local `BAAI/bge-small-en-v1.5` embeddings, and metadata `university`, `page_label`, and `source_file`. Export exactly `search_prospectus(query: str, university: Optional[str] = None) -> RetrievalResult` from `src.schemas`. Handle Chroma cosine distance correctly; if similarity is below 0.72 or evidence is missing return the exact `RetrievalResult(found=False, answer_context="Not found in prospectus.", citations=[])`. Add focused tests and never invent prospectus facts.”
