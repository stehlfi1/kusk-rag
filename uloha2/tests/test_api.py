"""Integration tests for API endpoints — real HTTP requests, real data."""

import json

import pytest
from django.test import Client


@pytest.fixture(autouse=True)
def _use_indexed_chroma(indexed_chroma_dir, settings):
    """Point CHROMA_DB_DIR to session-scoped pre-indexed ChromaDB."""
    settings.CHROMA_DB_DIR = indexed_chroma_dir


@pytest.fixture
def api():
    return Client()


@pytest.mark.django_db
class TestAskEndpointValidation:
    """Fast tests — no LLM calls, just error handling."""

    def test_empty_question_returns_400(self, api):
        response = api.post(
            "/api/ask",
            data=json.dumps({"question": ""}),
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_missing_question_returns_400(self, api):
        response = api.post(
            "/api/ask",
            data=json.dumps({}),
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_get_method_rejected(self, api):
        response = api.get("/api/ask")
        assert response.status_code == 405


@pytest.mark.slow
@pytest.mark.django_db
class TestAskEndpointLLM:
    """Slow tests — require real LLM. Run with --run-slow."""

    def test_returns_answer_with_sources(self, api):
        response = api.post(
            "/api/ask",
            data=json.dumps(
                {"question": "Kdo je zadavatelem zakázky na interaktivní panely?"}
            ),
            content_type="application/json",
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert len(data["answer"]) > 0
        assert "sources" in data
        assert len(data["sources"]) > 0
        assert "filename" in data["sources"][0]
        assert "page_number" in data["sources"][0]

    def test_answer_references_correct_document(self, api):
        response = api.post(
            "/api/ask",
            data=json.dumps(
                {
                    "question": "Co je předmětem kupní smlouvy na vybavení školní kuchyně?"
                }
            ),
            content_type="application/json",
        )
        data = response.json()
        source_filenames = [s["filename"] for s in data["sources"]]
        assert "04_vybaveni_skolni_kuchyne.pdf" in source_filenames

    def test_answer_contains_relevant_info(self, api):
        response = api.post(
            "/api/ask",
            data=json.dumps(
                {"question": "Jaké plavidlo se pořizuje pro záchrannou službu?"}
            ),
            content_type="application/json",
        )
        data = response.json()
        answer_lower = data["answer"].lower()
        assert any(
            term in answer_lower for term in ["plavidlo", "záchran", "loď", "člun"]
        ), f"Answer doesn't mention the vessel: {data['answer'][:200]}"

    def test_response_includes_duration(self, api):
        response = api.post(
            "/api/ask",
            data=json.dumps({"question": "test"}),
            content_type="application/json",
        )
        data = response.json()
        assert "duration_ms" in data
        assert data["duration_ms"] > 0


@pytest.mark.django_db
class TestDocumentsEndpoint:
    def test_lists_all_indexed_documents(self, api, populated_documents):
        response = api.get("/api/documents")
        assert response.status_code == 200
        data = response.json()
        assert len(data["documents"]) == 10

        for doc in data["documents"]:
            assert doc["indexed"] is True
            assert doc["page_count"] > 0
            assert doc["filename"].endswith(".pdf")


@pytest.mark.slow
@pytest.mark.django_db
class TestLogsEndpoint:
    def test_ask_creates_log_entry(self, api):
        api.post(
            "/api/ask",
            data=json.dumps({"question": "test otázka"}),
            content_type="application/json",
        )

        response = api.get("/api/logs")
        data = response.json()
        assert len(data["logs"]) >= 1

        log = data["logs"][0]
        assert log["question"] == "test otázka"
        assert len(log["answer"]) > 0
        assert isinstance(log["sources"], list)
        assert log["duration_ms"] > 0


@pytest.mark.django_db
class TestIndexEndpoint:
    def test_index_returns_counts(self, api):
        response = api.post("/api/index")
        assert response.status_code == 200
        data = response.json()
        assert data["total_documents"] == 10
        assert data["total_chunks"] > 0
