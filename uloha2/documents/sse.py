"""Server-Sent Events endpoint for real-time dashboard updates.

Separate module — not mixed into views.py or indexer.py.
Reads IndexEvent records from the DB and streams them to the browser.
"""

import json
import logging
import time
from datetime import timedelta

from django.http import StreamingHttpResponse
from django.utils import timezone
from django.views.decorators.http import require_GET

from documents.models import IndexEvent

logger = logging.getLogger(__name__)

POLL_INTERVAL = 2
CLEANUP_EVERY = 100  # iterations


def _event_stream(last_id: int = 0):
    iterations = 0
    while True:
        events = IndexEvent.objects.filter(id__gt=last_id).order_by("id")
        for event in events:
            data = json.dumps(event.payload, ensure_ascii=False)
            yield f"event: {event.event_type}\ndata: {data}\nid: {event.id}\n\n"
            last_id = event.id

        iterations += 1
        if iterations % CLEANUP_EVERY == 0:
            cutoff = timezone.now() - timedelta(hours=24)
            deleted, _ = IndexEvent.objects.filter(created_at__lt=cutoff).delete()
            if deleted:
                logger.info("Cleaned up %d old events", deleted)

        time.sleep(POLL_INTERVAL)


@require_GET
def event_stream(request):
    last_id = int(request.headers.get("Last-Event-ID", 0))

    response = StreamingHttpResponse(
        _event_stream(last_id),
        content_type="text/event-stream",
    )
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    return response
