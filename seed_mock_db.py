"""Seed local, illustrative admissions samples without API or database logins.

Mock values are conspicuously marked as examples, not current official policy.
The installed ChromaDB package is the only dependency required by this script.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

import chromadb


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "chroma_db"
COLLECTION_NAME = "admitguide_mock"
VECTOR_SIZE = 384
NOT_FOUND = "Not found in prospectus."
DISCLAIMER = (
    "This is general, non-binding guidance; admission is not guaranteed. "
    "Verify current requirements with the university."
)

# Values are intentionally illustrative demo fixtures, not claimed current facts.
MOCK_CHUNKS: tuple[dict[str, Any], ...] = (
    {
        "id": "nust-demo-eligibility",
        "university": "NUST",
        "source_file": "NUST_Prospectus_2026_DEMO.txt",
        "page_label": "1",
        "topic": "eligibility",
        "text": "DEMO SAMPLE ONLY — NUST eligibility excerpt: applicants should verify the required HSSC subjects and minimum marks in the current official prospectus. The example selection formula used in this demo is 10% Matric, 15% FSc, and 75% NET.",
    },
    {
        "id": "nust-demo-fees",
        "university": "NUST",
        "source_file": "NUST_Fees_2026_DEMO.txt",
        "page_label": "2",
        "topic": "fees",
        "text": "DEMO SAMPLE ONLY — NUST fee excerpt: tuition and admission dues vary by program and may change each year. Consult the current official NUST fee schedule before making a budget. A sample annual planning amount in this fixture is PKR 300000.",
    },
    {
        "id": "nust-demo-deadline",
        "university": "NUST",
        "source_file": "NUST_Prospectus_2026_DEMO.txt",
        "page_label": "3",
        "topic": "deadlines",
        "text": "DEMO SAMPLE ONLY — Fictional NUST timeline for testing only: sample application deadline 2026-07-15 and sample NET date 2026-07-25. These are invented fixture dates, not official dates; check the official admissions calendar.",
    },
    {
        "id": "nust-demo-closing-merit",
        "university": "NUST",
        "source_file": "NUST_Prospectus_2026_DEMO.txt",
        "page_label": "4",
        "topic": "historical merit",
        "text": "DEMO SAMPLE ONLY — Fictional NUST BS Computer Science sample closing merit 78.0% for testing recommendation displays. This is not a real or verified historical cutoff; official closing merit varies by school, program, and selection list.",
    },
    {
        "id": "fast-demo-eligibility",
        "university": "FAST-NUCES",
        "source_file": "FAST_Prospectus_2026_DEMO.txt",
        "page_label": "1",
        "topic": "eligibility",
        "text": "DEMO SAMPLE ONLY — FAST-NUCES eligibility excerpt: confirm current subject combinations and minimum marks in the official prospectus. The example selection formula used here is 10% Matric, 40% FSc, and 50% NU Test; SAT basis and rules must be verified.",
    },
    {
        "id": "fast-demo-fees",
        "university": "FAST-NUCES",
        "source_file": "FAST_Fees_2026_DEMO.txt",
        "page_label": "2",
        "topic": "fees",
        "text": "DEMO SAMPLE ONLY — FAST-NUCES fee excerpt: tuition is modeled as a fee per credit hour, with admission dues and other charges potentially billed separately. This fixture uses PKR 12000 per credit hour as a sample only; verify the official current fee schedule.",
    },
    {
        "id": "fast-demo-deadline",
        "university": "FAST-NUCES",
        "source_file": "FAST_Prospectus_2026_DEMO.txt",
        "page_label": "3",
        "topic": "deadlines",
        "text": "DEMO SAMPLE ONLY — Fictional FAST-NUCES sample application deadline 2026-07-20 for testing only. It is not an official date; deadlines change by intake and must be checked on the official admissions portal.",
    },
    {
        "id": "fast-demo-closing-merit",
        "university": "FAST-NUCES",
        "source_file": "FAST_Prospectus_2026_DEMO.txt",
        "page_label": "4",
        "topic": "historical merit",
        "text": "DEMO SAMPLE ONLY — Fictional FAST-NUCES BS Computer Science sample closing aggregate 76.5% for testing only. This is not a real or verified historical cutoff; aggregates vary by program, campus, and cycle.",
    },
    {
        "id": "comsats-demo-eligibility",
        "university": "COMSATS",
        "source_file": "COMSATS_Prospectus_2026_DEMO.txt",
        "page_label": "1",
        "topic": "eligibility",
        "text": "DEMO SAMPLE ONLY — COMSATS eligibility excerpt: check the official current prospectus for program subjects, minimum marks, and NTS NAT requirements. The example selection formula used in the fixture is 10% Matric, 40% FSc, and 50% NTS NAT.",
    },
    {
        "id": "comsats-demo-fees",
        "university": "COMSATS",
        "source_file": "COMSATS_Fees_2026_DEMO.txt",
        "page_label": "2",
        "topic": "fees",
        "text": "DEMO SAMPLE ONLY — COMSATS fee excerpt: tuition and admission charges differ by campus and program. The sample annual planning amount is PKR 250000; verify the applicable current official campus fee schedule.",
    },
    {
        "id": "comsats-demo-deadline",
        "university": "COMSATS",
        "source_file": "COMSATS_Prospectus_2026_DEMO.txt",
        "page_label": "3",
        "topic": "deadlines",
        "text": "DEMO SAMPLE ONLY — Fictional COMSATS sample application deadline 2026-07-18 for testing only. It is not an official date; deadlines are intake- and campus-specific and must be verified on the campus admissions portal.",
    },
    {
        "id": "comsats-demo-closing-merit",
        "university": "COMSATS",
        "source_file": "COMSATS_Prospectus_2026_DEMO.txt",
        "page_label": "4",
        "topic": "historical merit",
        "text": "DEMO SAMPLE ONLY — Fictional COMSATS Islamabad BS Computer Science sample closing aggregate 74.0% for testing displays only. This is not a real or verified historical cutoff; consult verified official historical data.",
    },
    {
        "id": "au-demo-eligibility",
        "university": "Air University (AU)",
        "source_file": "AU_Prospectus_2026_DEMO.txt",
        "page_label": "1",
        "topic": "eligibility",
        "text": "DEMO SAMPLE ONLY — Air University Islamabad eligibility excerpt: verify current degree-specific subject and minimum marks requirements with the official prospectus. The example Engineering/CS formula used in this fixture is 15% Matric, 35% FSc, and 50% AU CBT/NAT, subject to current official rules.",
    },
    {
        "id": "au-demo-fees",
        "university": "Air University (AU)",
        "source_file": "AU_Fees_2026_DEMO.txt",
        "page_label": "2",
        "topic": "fees",
        "text": "DEMO SAMPLE ONLY — Air University Islamabad fees vary across program and campus. This fixture uses PKR 11000 per credit hour as an illustrative planning number only; verify the official current fee schedule.",
    },
    {
        "id": "au-demo-deadline",
        "university": "Air University (AU)",
        "source_file": "AU_Prospectus_2026_DEMO.txt",
        "page_label": "3",
        "topic": "deadlines",
        "text": "DEMO SAMPLE ONLY — Fictional Air University Islamabad sample application deadline 2026-07-22 for testing only. It is not an official date; consult the AU admissions portal for the current cycle.",
    },
    {
        "id": "au-demo-closing-merit",
        "university": "Air University (AU)",
        "source_file": "AU_Prospectus_2026_DEMO.txt",
        "page_label": "4",
        "topic": "historical merit",
        "text": "DEMO SAMPLE ONLY — Fictional Air University Islamabad BS Computer Science sample closing aggregate 72.0% for testing only. This is not a real or verified historical cutoff; use verified university-published data.",
    },
)


def mock_vectorize(text: str) -> list[float]:
    """Produce a reproducible local hash vector for mock-only search."""
    vector = [0.0] * VECTOR_SIZE
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % VECTOR_SIZE
        vector[index] += 1.0 if digest[4] & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def seed_mock_db() -> int:
    """Create or replace the local demo collection; does not touch other collections."""
    client = chromadb.PersistentClient(path=str(DB_PATH))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception as exc:
        if "does not exist" not in str(exc).lower():
            raise
    collection = client.create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "fixture": "illustrative-demo-only"},
    )
    collection.add(
        ids=[chunk["id"] for chunk in MOCK_CHUNKS],
        documents=[chunk["text"] for chunk in MOCK_CHUNKS],
        metadatas=[
            {
                key: value
                for key, value in chunk.items()
                if key not in {"id", "text"}
            }
            for chunk in MOCK_CHUNKS
        ],
        embeddings=[mock_vectorize(chunk["text"]) for chunk in MOCK_CHUNKS],
    )
    return collection.count()


if __name__ == "__main__":
    print(f"Seeded {seed_mock_db()} demo-only prospectus chunks into {DB_PATH}")
