
"""Ingest official university documents (PDFs and website snapshots) into ChromaDB."""

from pathlib import Path
import re

import chromadb
from pypdf import PdfReader

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.retriever import model_cache_dir
from src.sources import is_unchanged, read_snapshot, source_for, sources


EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "admitguide_prospectus"
STAGING_COLLECTION_NAME = f"{COLLECTION_NAME}__staging"
BACKUP_COLLECTION_NAME = f"{COLLECTION_NAME}__previous"


def _collection_or_none(client, name):
    try:
        return client.get_collection(name)
    except Exception:
        return None


def _swap_in_staging(client, staging) -> None:
    """Make ``staging`` the live collection; on any failure keep the previous one live.

    The previous collection is renamed to a backup first and deleted only after the
    staging collection has the live name, so no step leaves the app without an index.
    """
    previous = _collection_or_none(client, COLLECTION_NAME)
    if _collection_or_none(client, BACKUP_COLLECTION_NAME) is not None:
        client.delete_collection(BACKUP_COLLECTION_NAME)
    try:
        if previous is not None:
            previous.modify(name=BACKUP_COLLECTION_NAME)
        staging.modify(name=COLLECTION_NAME)
    except Exception:
        if previous is not None and _collection_or_none(client, COLLECTION_NAME) is None:
            previous.modify(name=COLLECTION_NAME)
        if _collection_or_none(client, STAGING_COLLECTION_NAME) is not None:
            client.delete_collection(STAGING_COLLECTION_NAME)
        raise
    if previous is not None:
        client.delete_collection(BACKUP_COLLECTION_NAME)

UNIVERSITIES = {
    "NUST": ["nust"],
    "FAST-NUCES": ["fast", "fast_nuces", "fast-nuces"],
    "COMSATS": ["comsats"],
    "Air University": ["au", "air_university", "air-university"],
}


def identify_university(filename: str) -> str:
    """Identify the university from its PDF filename."""
    name = Path(filename).stem.lower()

    for university, aliases in UNIVERSITIES.items():
        if any(
            re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", name)
            for alias in aliases
        ):
            return university

    raise ValueError(
        f"Unsupported university in filename: {filename}"
    )


def read_pdf_pages(pdf_path: Path) -> list[Document]:
    """Extract each PDF page with its source metadata."""
    university = identify_university(pdf_path.name)
    reader = PdfReader(str(pdf_path))

    if reader.is_encrypted:
        raise ValueError(f"Encrypted PDF cannot be read: {pdf_path.name}")

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if not text.strip():
            continue

        documents.append(
            Document(
                text=text,
                metadata={
                    "university": university,
                    "page_label": str(page_number),
                    "source_file": pdf_path.name,
                },
            )
        )

    return documents


def read_web_snapshot(path: Path) -> list[Document]:
    """One website snapshot as a single page, with its address and collection date.

    Only a registered file whose content still matches its hash is read. The address and
    date are kept as metadata but not embedded, so they do not affect the search.
    """
    source = source_for(f"[{path.name}, Page 1]")
    if source is None or not is_unchanged(path.name):
        print(f"Skipped (not registered or changed): {path.name}")
        return []
    extra = {"source_type": source.kind, "source_url": source.url or "",
             "retrieved_on": source.retrieved_on}
    return [Document(
        text=f"{source.title}\n{read_snapshot(path)}",
        metadata={"university": identify_university(path.name), "page_label": "1",
                  "source_file": path.name, **extra},
        excluded_embed_metadata_keys=list(extra),
        excluded_llm_metadata_keys=list(extra),
    )]


def ingest_pdf_directory(
    input_dir: Path = Path("data/raw_pdfs"),
    persist_dir: Path = Path("chroma_db"),
) -> int:
    """Ingest official PDFs and registered web snapshots; return the indexed node count."""

    input_dir = Path(input_dir)
    persist_dir = Path(persist_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {input_dir}")

    pdf_files = sorted(input_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {input_dir}"
        )

    documents = []

    for pdf_path in pdf_files:
        print(f"Reading: {pdf_path.name}")
        documents.extend(read_pdf_pages(pdf_path))

    # Snapshots are registered for data/raw_pdfs only, so another folder adds none.
    snapshots = sorted(p for p in input_dir.glob("*.txt") if p.name in sources())
    for path in snapshots:
        print(f"Reading: {path.name}")
        documents.extend(read_web_snapshot(path))

    if not documents:
        raise ValueError("No readable text found in the PDF files.")

    splitter = SentenceSplitter(
        chunk_size=512,
        chunk_overlap=80,
    )

    nodes = splitter.get_nodes_from_documents(documents)

    if not nodes:
        raise ValueError("PDF documents could not be split into chunks.")

    persist_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(persist_dir)
    )

    # A run that stopped between the two renames leaves only the backup: restore it.
    if (_collection_or_none(client, COLLECTION_NAME) is None
            and _collection_or_none(client, BACKUP_COLLECTION_NAME) is not None):
        client.get_collection(BACKUP_COLLECTION_NAME).modify(name=COLLECTION_NAME)

    # Build into a staging collection first. The live collection is replaced only
    # after every chunk is embedded, so a failed run (for example a missing model)
    # leaves the previous index intact, and a rerun never duplicates records.
    try:
        client.delete_collection(STAGING_COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=STAGING_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    vector_store = ChromaVectorStore(
        chroma_collection=collection
    )

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store
    )

    embedding_model = HuggingFaceEmbedding(
        model_name=EMBED_MODEL,
        device="cpu",
        cache_folder=model_cache_dir(),
    )

    try:
        VectorStoreIndex(
            nodes,
            storage_context=storage_context,
            embed_model=embedding_model,
            show_progress=True,
        )
        if collection.count() != len(nodes):
            raise RuntimeError(
                f"Indexed {collection.count()} records for {len(nodes)} chunks."
            )
    except Exception:
        client.delete_collection(STAGING_COLLECTION_NAME)
        raise

    _swap_in_staging(client, collection)

    print(f"\nPDF files processed: {len(pdf_files)}")
    print(f"Web snapshots processed: {len(snapshots)}")
    print(f"Pages extracted: {len(documents)}")
    print(f"Chunks indexed: {len(nodes)}")
    print(f"Database location: {persist_dir.resolve()}")

    return len(nodes)


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()  # optional HF_HOME for the model cache; no keys are needed here
    ingest_pdf_directory()
