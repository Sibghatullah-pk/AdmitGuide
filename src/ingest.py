
"""Ingest official university prospectus PDFs into persistent ChromaDB."""

from pathlib import Path
import re

import chromadb
from pypdf import PdfReader

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore


EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "admitguide_prospectus"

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


def ingest_pdf_directory(
    input_dir: Path = Path("data/raw_pdfs"),
    persist_dir: Path = Path("chroma_db"),
) -> int:
    """Ingest official prospectus PDFs and return indexed node count."""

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

    # Rebuild only our own prospectus collection.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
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
    )

    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embedding_model,
        show_progress=True,
    )

    print(f"\nPDF files processed: {len(pdf_files)}")
    print(f"Pages extracted: {len(documents)}")
    print(f"Chunks indexed: {len(nodes)}")
    print(f"Database location: {persist_dir.resolve()}")

    return len(nodes)


if __name__ == "__main__":
    ingest_pdf_directory()
