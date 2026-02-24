"""Document indexing: PDF extraction → LlamaIndex chunking/embedding → ChromaDB."""

import hashlib
import logging
import time
from pathlib import Path

import chromadb
import fitz
from django.conf import settings
from django.utils import timezone
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

logger = logging.getLogger(__name__)


_embed_model_cache = None


def get_embed_model():
    """Get the configured HuggingFace embedding model (cached singleton)."""
    global _embed_model_cache
    if _embed_model_cache is None:
        model_name = getattr(
            settings, "EMBEDDING_MODEL", "intfloat/multilingual-e5-large"
        )
        _embed_model_cache = HuggingFaceEmbedding(model_name=model_name)
    return _embed_model_cache


def _file_hash(path: Path) -> str:
    """Compute MD5 hash of a file's contents."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_text_from_pdf(pdf_path: Path) -> list[dict]:
    """Extract text from a PDF file, returning a list of page dicts.

    Each dict contains:
        - page_number: int (1-indexed)
        - text: str (extracted text content)
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(str(pdf_path))
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        pages.append({"page_number": i + 1, "text": text})
    doc.close()
    return pages


def pdf_to_llama_documents(pdf_path: Path) -> tuple[list[Document], int]:
    """Convert a PDF into LlamaIndex Document objects (one per page).

    Returns (documents, page_count).
    """
    pages = extract_text_from_pdf(pdf_path)
    filename = Path(pdf_path).name
    documents = []
    for page in pages:
        if not page["text"].strip():
            continue
        doc = Document(
            text=page["text"],
            metadata={
                "filename": filename,
                "page_number": page["page_number"],
            },
        )
        documents.append(doc)
    return documents, len(pages)


def index_directory(
    data_dir: Path,
    chroma_persist_dir: Path | None = None,
) -> dict:
    """Index PDFs incrementally — only process new or changed files."""
    from documents.models import Document as DjangoDocument

    data_dir = Path(data_dir)
    if chroma_persist_dir is None:
        chroma_persist_dir = Path(settings.CHROMA_DB_DIR)

    total_start = time.monotonic()

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in %s", data_dir)
        return {"total_documents": 0, "total_chunks": 0}

    logger.info("=== INDEXING START === %d PDFs in %s", len(pdf_files), data_dir)

    # Compute current file hashes
    t0 = time.monotonic()
    current_files = {}
    for pdf_path in pdf_files:
        current_files[pdf_path.name] = _file_hash(pdf_path)
    logger.info("File hashes computed (%.1fms)", (time.monotonic() - t0) * 1000)

    # Load existing document records
    existing_docs = {doc.filename: doc for doc in DjangoDocument.objects.all()}

    # Determine what changed
    new_files = []
    changed_files = []
    unchanged_files = []

    for filename, file_hash in current_files.items():
        if filename not in existing_docs:
            new_files.append(filename)
        elif existing_docs[filename].content_hash != file_hash:
            changed_files.append(filename)
        else:
            unchanged_files.append(filename)

    removed_files = [f for f in existing_docs if f not in current_files]

    logger.info(
        "Incremental check: %d new, %d changed, %d removed, %d unchanged",
        len(new_files),
        len(changed_files),
        len(removed_files),
        len(unchanged_files),
    )

    # Set up ChromaDB
    chroma_dir = Path(chroma_persist_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    chroma_client = chromadb.PersistentClient(path=str(chroma_persist_dir))
    chroma_collection = chroma_client.get_or_create_collection("documents")
    logger.info(
        "ChromaDB initialized: %d existing chunks (%.1fms)",
        chroma_collection.count(),
        (time.monotonic() - t0) * 1000,
    )

    # Remove chunks for changed and removed files
    files_to_remove = changed_files + removed_files
    if files_to_remove:
        for filename in files_to_remove:
            results = chroma_collection.get(
                where={"filename": filename},
                include=[],
            )
            if results["ids"]:
                chroma_collection.delete(ids=results["ids"])
                logger.info("  Removed %d chunks for %s", len(results["ids"]), filename)

        DjangoDocument.objects.filter(filename__in=removed_files).delete()

    files_to_index = new_files + changed_files

    if not files_to_index:
        total_chunks = chroma_collection.count()
        total_s = time.monotonic() - total_start
        logger.info(
            "=== INDEXING DONE (no changes to embed) === %d chunks in %.1fs",
            total_chunks,
            total_s,
        )
        return {"total_documents": len(pdf_files), "total_chunks": total_chunks}

    # Extract only new/changed PDFs
    t0 = time.monotonic()
    all_documents = []
    page_counts = {}
    for filename in files_to_index:
        pdf_path = data_dir / filename
        t_pdf = time.monotonic()
        docs, page_count = pdf_to_llama_documents(pdf_path)
        all_documents.extend(docs)
        page_counts[filename] = page_count
        logger.info(
            "  Extracted %s: %d pages, %d docs (%.1fms)",
            filename,
            page_count,
            len(docs),
            (time.monotonic() - t_pdf) * 1000,
        )
    logger.info(
        "PDF extraction done: %d documents (%.1fs)",
        len(all_documents),
        time.monotonic() - t0,
    )

    # Embed and store
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    t0 = time.monotonic()
    embed_model = get_embed_model()
    logger.info("Embedding model loaded (%.1fs)", time.monotonic() - t0)

    splitter = SentenceSplitter(
        chunk_size=getattr(settings, "CHUNK_SIZE", 512),
        chunk_overlap=getattr(settings, "CHUNK_OVERLAP", 50),
    )

    t0 = time.monotonic()
    logger.info("Embedding %d documents...", len(all_documents))
    VectorStoreIndex.from_documents(
        all_documents,
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=[splitter],
        show_progress=True,
    )
    logger.info("Embedding + indexing done (%.1fs)", time.monotonic() - t0)

    total_chunks = chroma_collection.count()

    # Update Django Document records for indexed files
    for filename in files_to_index:
        DjangoDocument.objects.update_or_create(
            filename=filename,
            defaults={
                "page_count": page_counts[filename],
                "indexed": True,
                "indexed_at": timezone.now(),
                "content_hash": current_files[filename],
            },
        )

    # Backfill hashes for unchanged files that might not have one yet
    for filename in unchanged_files:
        DjangoDocument.objects.filter(
            filename=filename,
            content_hash="",
        ).update(content_hash=current_files[filename])

    total_s = time.monotonic() - total_start
    logger.info(
        "=== INDEXING DONE === %d new/changed, %d total, %d chunks in %.1fs",
        len(files_to_index),
        len(pdf_files),
        total_chunks,
        total_s,
    )
    return {"total_documents": len(pdf_files), "total_chunks": total_chunks}
