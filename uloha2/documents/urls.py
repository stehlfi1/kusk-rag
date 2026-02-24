from django.urls import path

from . import sse, views

urlpatterns = [
    path("ask", views.ask, name="ask"),
    path("index", views.index_documents, name="index"),
    path("documents", views.list_documents, name="documents"),
    path("logs", views.list_logs, name="logs"),
    path("status", views.status, name="status"),
    path("events", sse.event_stream, name="events"),
]
