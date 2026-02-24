"""Django views for the RAG API endpoints."""

import json
import logging
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from .indexer import index_directory
from .models import Document, IndexRun, QueryLog
from .rag import ask as rag_ask

logger = logging.getLogger(__name__)


def dashboard(request):
    """GET / — serve the dashboard UI."""
    return render(
        request,
        "documents/dashboard.html",
        {
            "provider": settings.LLM_PROVIDER,
            "model": settings.LLM_MODEL,
        },
    )


@csrf_exempt
@require_POST
def ask(request):
    """POST /api/ask — answer a question based on indexed documents."""
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        logger.warning("ask: invalid JSON body")
        return JsonResponse({"error": "Invalid JSON body"}, status=400)

    question = body.get("question", "").strip()
    if not question:
        return JsonResponse({"error": "Missing or empty 'question' field"}, status=400)

    logger.info("ask: received question=%r", question[:120])

    try:
        response = rag_ask(question)
    except Exception as e:
        logger.exception("ask: LLM call failed")
        return JsonResponse(
            {"error": f"LLM service unavailable: {e}"},
            status=503,
        )

    logger.info("ask: responded in %dms", response.get("duration_ms", 0))
    return JsonResponse(response)


@csrf_exempt
@require_POST
def index_documents(request):
    """POST /api/index — trigger document indexing from data/ directory."""
    data_dir = Path(settings.DATA_DIR)
    if not data_dir.exists():
        return JsonResponse(
            {"error": f"Data directory not found: {data_dir}"}, status=404
        )

    result = index_directory(data_dir)
    return JsonResponse(result)


@require_GET
def list_documents(request):
    """GET /api/documents — list all indexed documents."""
    docs = Document.objects.all()
    return JsonResponse(
        {
            "documents": [
                {
                    "id": doc.id,
                    "filename": doc.filename,
                    "title": doc.title,
                    "page_count": doc.page_count,
                    "indexed": doc.indexed,
                    "indexed_at": (
                        doc.indexed_at.isoformat() if doc.indexed_at else None
                    ),
                }
                for doc in docs
            ]
        }
    )


@require_GET
def list_logs(request):
    """GET /api/logs — list query history."""
    logs = QueryLog.objects.all()[:100]
    return JsonResponse(
        {
            "logs": [
                {
                    "id": log.id,
                    "question": log.question,
                    "answer": log.answer,
                    "sources": log.sources,
                    "duration_ms": log.duration_ms,
                    "created_at": log.created_at.isoformat(),
                }
                for log in logs
            ]
        }
    )


@require_GET
def status(request):
    """GET /api/status — indexing status + system info."""
    latest_run = IndexRun.objects.order_by("-started_at").first()
    doc_count = Document.objects.filter(indexed=True).count()
    return JsonResponse(
        {
            "index_status": latest_run.status if latest_run else "none",
            "index_error": (
                latest_run.error if latest_run and latest_run.status == "failed" else ""
            ),
            "documents_indexed": doc_count,
            "llm_provider": settings.LLM_PROVIDER,
            "llm_model": settings.LLM_MODEL,
        }
    )
