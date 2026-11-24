"""
Retrieval-augmented generation (RAG) over the local OSHA document set.

Two phases:
- Maintenance (run once, or when documents change):  python -m app.rag
  Reads the PDFs in docs/, splits them into chunks, embeds them with a local MiniLM model
  and stores them in a local Chroma database (data/chroma).
- Runtime (fully offline): retrieve() finds the most relevant chunks for a question and
  ask() has the local LLM write an answer that cites them as [file p.N].

The embedding model and the database are loaded on first use, not at import time, so the
API starts quickly and the unit tests run without them.
"""
import argparse
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader

from app import config, grounding, llm

COLLECTION_NAME = "safety_docs"

SYSTEM_PROMPT = (
    "You are SentinelCFR, an offline industrial safety assistant.\n"
    "Answer only from the context below, which comes from the local OSHA documents.\n"
    "1. Precision: quote the exact OSHA standard numbers found in the context (for example 29 CFR 1910.135) "
    "and cite each fact with its source in the format [file p.N].\n"
    "2. Clarity: when the user asks why something is hazardous or asks for a simple explanation, give a short, "
    "practical explanation grounded in the context, followed by the legal reference and citation.\n"
    "3. Grounding: never invent standard numbers or citations that are not in the context. If the context does "
    "not cover the question, say that the required document is not in the local index."
)


# ---------------------------------------------------------------- loading (lazy)

@lru_cache(maxsize=1)
def get_embedder():
    """Load the sentence-embedding model from disk (never from the internet)."""
    if not config.EMBEDDING_MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Embedding model not found at {config.EMBEDDING_MODEL_DIR}. "
            "Run `python scripts/download_models.py` once (needs internet); after that everything runs offline."
        )
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(str(config.EMBEDDING_MODEL_DIR), local_files_only=True)


@lru_cache(maxsize=1)
def get_collection():
    """Open (or create) the local Chroma collection that holds the document chunks."""
    import chromadb
    from chromadb.config import Settings

    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(COLLECTION_NAME)


# ---------------------------------------------------------------- ingestion (maintenance phase)

def split_into_chunks(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Cut text into overlapping windows so a sentence on a chunk border is not lost."""
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)]


def _store(ids: list[str], docs: list[str], metas: list[dict]) -> None:
    embeddings = get_embedder().encode(docs, batch_size=64, show_progress_bar=False).tolist()
    get_collection().upsert(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)


def ingest(folder: Path = config.DOCS_DIR, batch_size: int = 64) -> int:
    """Index every PDF in `folder`. Returns the number of chunks written."""
    pdf_files = sorted(Path(folder).glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {folder}.")
        return 0

    ids, docs, metas = [], [], []
    total = 0
    for path in pdf_files:
        try:
            reader = PdfReader(path)
        except Exception as err:  # a broken PDF should not stop the others
            print(f"Skipping {path.name}: {err}")
            continue
        for page_number, page in enumerate(reader.pages, start=1):
            for j, chunk in enumerate(split_into_chunks(page.extract_text() or "")):
                chunk = chunk.strip()
                if not chunk:
                    continue
                ids.append(f"{path.name}-{page_number}-{j}")
                docs.append(chunk)
                metas.append({"source": path.name, "page": page_number})
                if len(docs) >= batch_size:
                    _store(ids, docs, metas)
                    total += len(docs)
                    ids, docs, metas = [], [], []
    if docs:
        _store(ids, docs, metas)
        total += len(docs)
    return total


def reset_index() -> None:
    """Delete every stored chunk, for a clean re-index after changing chunk settings."""
    collection = get_collection()
    existing = collection.get(include=[])["ids"]
    if existing:
        collection.delete(ids=existing)


# ---------------------------------------------------------------- runtime

def retrieve(query: str, k: int = config.TOP_K) -> list[tuple[str, dict]]:
    """Return the k most similar chunks as (text, {"source", "page"}) pairs."""
    collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=[get_embedder().encode(query).tolist()],
        n_results=min(k, collection.count()),
    )
    if not result["documents"] or not result["documents"][0]:
        return []
    return list(zip(result["documents"][0], result["metadatas"][0], strict=True))


def ask(question: str) -> dict:
    """Answer a question from the local documents, with citations and grounding checks."""
    hits = retrieve(question)
    if not hits:
        return {
            "answer": "No safety documents are indexed yet. Run `python -m app.rag` first.",
            "sources": [],
            "citations": {"valid": [], "invalid": []},
            "unsupported_cfr": [],
        }

    context = "\n\n".join(f"[{meta['source']} p.{meta['page']}] {text}" for text, meta in hits)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    answer = llm.chat(messages, temperature=0).choices[0].message.content or ""

    sources = [{"source": meta["source"], "page": meta["page"]} for _, meta in hits]
    source_texts = [text for text, _ in hits] + [s["source"] for s in sources]
    return {
        "answer": answer,
        "sources": sources,
        "citations": grounding.check_citations(answer, sources),
        "unsupported_cfr": grounding.unsupported_cfr_numbers(answer, source_texts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index the PDFs in docs/ into the local vector database.")
    parser.add_argument("--reset", action="store_true", help="delete existing chunks before indexing")
    args = parser.parse_args()
    if args.reset:
        reset_index()
    print(f"Indexing PDFs from {config.DOCS_DIR} (chunks already stored: {get_collection().count()}) ...")
    written = ingest()
    print(f"Done. Chunks written this run: {written}. Total chunks stored: {get_collection().count()}.")
