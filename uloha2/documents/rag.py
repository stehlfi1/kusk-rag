"""RAG pipeline: LlamaIndex retrieval from ChromaDB + LLM query engine."""

import json
import logging
import time
from pathlib import Path

import chromadb
from django.conf import settings
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore

from .events import emit_log_added
from .indexer import get_embed_model
from .models import QueryLog

logger = logging.getLogger(__name__)


def get_llm(provider: str | None = None, model: str | None = None):
    """Create an LLM instance based on provider configuration.

    Supports: groq, gemini, anthropic, openai.
    Configured via LLM_PROVIDER and LLM_MODEL in .env.
    """
    if provider is None:
        provider = getattr(settings, "LLM_PROVIDER", "groq")
    if model is None:
        model = getattr(settings, "LLM_MODEL", "llama-3.3-70b-versatile")

    logger.info("Creating LLM: provider=%s model=%s", provider, model)

    if provider == "groq":
        from llama_index.llms.groq import Groq

        api_key = getattr(settings, "GROQ_API_KEY", "")
        return Groq(model=model, api_key=api_key)

    elif provider == "gemini":
        from llama_index.llms.google_genai import GoogleGenAI

        api_key = getattr(settings, "GOOGLE_API_KEY", "")
        return GoogleGenAI(model=model, api_key=api_key)

    elif provider == "anthropic":
        from llama_index.llms.anthropic import Anthropic

        api_key = getattr(settings, "ANTHROPIC_API_KEY", "")
        return Anthropic(model=model, api_key=api_key)

    elif provider == "openai":
        from llama_index.llms.openai import OpenAI

        api_key = getattr(settings, "OPENAI_API_KEY", "")
        return OpenAI(model=model, api_key=api_key)

    else:
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. "
            f"Supported: groq, gemini, anthropic, openai"
        )


def _get_index(chroma_persist_dir: Path | None = None) -> VectorStoreIndex | None:
    """Load existing VectorStoreIndex from ChromaDB."""
    if chroma_persist_dir is None:
        chroma_persist_dir = Path(settings.CHROMA_DB_DIR)

    t0 = time.monotonic()
    logger.info("Loading ChromaDB index from %s", chroma_persist_dir)
    client = chromadb.PersistentClient(path=str(chroma_persist_dir))
    try:
        chroma_collection = client.get_collection("documents")
    except Exception:
        logger.warning("ChromaDB collection 'documents' not found")
        return None

    doc_count = chroma_collection.count()
    logger.info(
        "ChromaDB collection loaded: %d chunks (%.1fms)",
        doc_count,
        (time.monotonic() - t0) * 1000,
    )

    t1 = time.monotonic()
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(
        vector_store, embed_model=get_embed_model()
    )
    logger.info("VectorStoreIndex created (%.1fms)", (time.monotonic() - t1) * 1000)
    return index


SYSTEM_PROMPT = """Jsi asistent pro vyhledávání v dokumentech krajského úřadu.
Odpovídej POUZE na základě poskytnutých úryvků z dokumentů.
Pokud odpověď není v dokumentech, řekni to.
Ke každé informaci uveď zdroj (název dokumentu a číslo stránky).
Odpovídej v češtině."""


def retrieve(
    query: str,
    chroma_persist_dir: Path | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """Retrieve relevant document chunks using LlamaIndex retriever.

    Returns list of dicts with 'text' and 'metadata' keys.
    """
    if not query.strip():
        return []

    if top_k is None:
        top_k = getattr(settings, "TOP_K", 5)

    logger.info("Retrieving chunks: query=%r top_k=%d", query[:80], top_k)

    index = _get_index(chroma_persist_dir)
    if index is None:
        logger.warning("No index available for retrieval")
        return []

    t0 = time.monotonic()
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(query)
    logger.info(
        "Retrieved %d chunks (%.1fms)", len(nodes), (time.monotonic() - t0) * 1000
    )

    chunks = []
    for node in nodes:
        chunks.append(
            {
                "text": node.text,
                "metadata": node.metadata,
            }
        )
    return chunks


def ask(question: str, chroma_persist_dir: Path | None = None) -> dict:
    """Ask a question using LlamaIndex query engine.

    Full pipeline: load index → create query engine with LLM → query → extract sources.

    Returns dict with 'answer', 'sources', and 'duration_ms'.
    """
    start_time = time.monotonic()
    logger.info("=== ASK START === question=%r", question[:120])

    # Step 1: Load index
    t0 = time.monotonic()
    index = _get_index(chroma_persist_dir)
    index_ms = (time.monotonic() - t0) * 1000
    if index is None:
        logger.warning("No index — returning early (%.1fms)", index_ms)
        return {
            "answer": "Žádné dokumenty nejsou indexovány.",
            "sources": [],
            "duration_ms": 0,
        }
    logger.info("Step 1/4 index loaded (%.1fms)", index_ms)

    # Step 2: Create LLM
    t0 = time.monotonic()
    llm = get_llm()
    logger.info("Step 2/4 LLM created (%.1fms)", (time.monotonic() - t0) * 1000)

    # Step 3: Query engine + LLM call
    t0 = time.monotonic()
    query_engine = index.as_query_engine(
        llm=llm,
        similarity_top_k=getattr(settings, "TOP_K", 5),
        system_prompt=SYSTEM_PROMPT,
    )
    logger.info("Query engine created, sending to LLM...")
    response = query_engine.query(question)
    answer = str(response)
    query_ms = (time.monotonic() - t0) * 1000
    logger.info(
        "Step 3/4 LLM response received (%.1fms) answer_len=%d", query_ms, len(answer)
    )

    # Step 4: Extract sources
    t0 = time.monotonic()
    sources = []
    if response.source_nodes:
        for node in response.source_nodes:
            meta = node.metadata
            sources.append(
                {
                    "filename": meta.get("filename", "unknown"),
                    "page_number": meta.get("page_number", 0),
                    "text_preview": node.text[:200],
                }
            )
    logger.info(
        "Step 4/4 sources extracted: %d sources (%.1fms)",
        len(sources),
        (time.monotonic() - t0) * 1000,
    )

    duration_ms = int((time.monotonic() - start_time) * 1000)

    result = {
        "answer": answer,
        "sources": sources,
        "duration_ms": duration_ms,
    }

    _log_query(question, answer, sources, duration_ms)
    _log_to_json_file(question, answer, sources, duration_ms)

    logger.info("=== ASK DONE === total=%dms question=%r", duration_ms, question[:80])
    return result


def _log_query(question: str, answer: str, sources: list, duration_ms: int):
    """Save query log to Django database and emit SSE event."""
    QueryLog.objects.create(
        question=question,
        answer=answer,
        sources=sources,
        duration_ms=duration_ms,
    )

    emit_log_added(
        {
            "question": question,
            "answer": answer,
            "sources": sources,
            "duration_ms": duration_ms,
        }
    )


def _log_to_json_file(question: str, answer: str, sources: list, duration_ms: int):
    """Append query log to JSON file."""
    log_dir = Path(getattr(settings, "LOG_DIR", Path(settings.BASE_DIR) / "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "queries.json"

    logs = []
    if log_file.exists():
        with open(log_file) as f:
            try:
                logs = json.load(f)
            except json.JSONDecodeError:
                logs = []

    logs.append(
        {
            "question": question,
            "answer": answer,
            "sources": sources,
            "duration_ms": duration_ms,
        }
    )

    with open(log_file, "w") as f:
        json.dump(logs, f, ensure_ascii=False, indent=2)
