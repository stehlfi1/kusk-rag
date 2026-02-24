"""Event emission for SSE push notifications.

Bridge between state-changing operations (indexer, RAG queries) and the SSE
stream. Writes IndexEvent records to the DB, which the SSE endpoint reads
and pushes to connected browsers.

Separate from views.py and indexer.py by design.
"""

import logging

from documents.models import IndexEvent

logger = logging.getLogger(__name__)


def emit_status_changed(index_status: str, documents_indexed: int, error: str = ""):
    IndexEvent.objects.create(
        event_type="status_changed",
        payload={
            "index_status": index_status,
            "documents_indexed": documents_indexed,
            "index_error": error,
        },
    )
    logger.info("Event: status_changed -> %s", index_status)


def emit_documents_updated():
    from documents.models import Document

    docs = Document.objects.all()
    IndexEvent.objects.create(
        event_type="documents_updated",
        payload={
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
        },
    )
    logger.info("Event: documents_updated")


def emit_log_added(log_entry: dict):
    IndexEvent.objects.create(
        event_type="log_added",
        payload=log_entry,
    )
    logger.info("Event: log_added")
