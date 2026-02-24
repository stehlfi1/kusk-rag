"""Integration tests for RAG pipeline — real retrieval, real LLM."""

import json
from pathlib import Path

import pytest
from django.conf import settings


@pytest.fixture(autouse=True)
def _use_indexed_chroma(indexed_chroma_dir, settings):
    """Point CHROMA_DB_DIR to session-scoped pre-indexed ChromaDB."""
    settings.CHROMA_DB_DIR = indexed_chroma_dir


@pytest.mark.django_db
class TestRetrieval:
    def test_retrieves_relevant_chunks(self):
        from documents.rag import retrieve

        results = retrieve("interaktivní panely")
        assert len(results) > 0

        filenames = [r["metadata"]["filename"] for r in results]
        assert "01_vyzva_interaktivni_panely.pdf" in filenames

    def test_retrieval_returns_metadata(self):
        from documents.rag import retrieve

        results = retrieve("vozidla")
        for r in results:
            assert "filename" in r["metadata"]
            assert "page_number" in r["metadata"]

    def test_retrieval_finds_correct_document(self):
        from documents.rag import retrieve

        results = retrieve("servis vozového parku")
        filenames = [r["metadata"]["filename"] for r in results]
        assert "08_servis_vozoveho_parku.pdf" in filenames


@pytest.mark.slow
@pytest.mark.django_db
class TestRAGAnswers:
    """These tests call the real LLM. Require --run-slow flag."""

    def test_answer_about_interaktivni_panely(self):
        from documents.rag import ask

        response = ask("Kdo je zadavatelem zakázky na interaktivní panely?")
        assert len(response["answer"]) > 10
        assert len(response["sources"]) > 0
        assert response["duration_ms"] > 0

    def test_answer_about_skolni_kuchyne(self):
        from documents.rag import ask

        response = ask("Co je předmětem kupní smlouvy na vybavení školní kuchyně?")
        answer_lower = response["answer"].lower()
        assert any(
            term in answer_lower
            for term in ["kuchyň", "vybavení", "kotel", "konvektomat"]
        ), f"Answer not relevant: {response['answer'][:300]}"

    def test_answer_references_source(self):
        from documents.rag import ask

        response = ask("Jaká škola opravuje sportovní hřiště?")
        assert len(response["sources"]) > 0
        assert any(
            s["filename"] == "06_havarijni_oprava_hriste.pdf"
            for s in response["sources"]
        )

    def test_answer_is_in_czech(self):
        from documents.rag import ask

        response = ask("Jaký hardware se nakupuje?")
        # Czech text should contain diacritics
        czech_chars = set("áčďéěíňóřšťúůýž")
        answer_chars = set(response["answer"].lower())
        has_czech = bool(czech_chars & answer_chars)
        assert (
            has_czech
        ), f"Answer doesn't appear to be in Czech: {response['answer'][:200]}"


@pytest.mark.slow
@pytest.mark.django_db
class TestQueryLogging:
    def test_ask_creates_db_log(self):
        from documents.models import QueryLog
        from documents.rag import ask

        ask("testovací dotaz pro log")

        log = QueryLog.objects.filter(question="testovací dotaz pro log").first()
        assert log is not None
        assert len(log.answer) > 0
        assert isinstance(log.sources, list)
        assert log.duration_ms > 0

    def test_ask_creates_json_log(self):
        from documents.rag import ask

        ask("dotaz pro JSON log")

        log_file = Path(settings.LOG_DIR) / "queries.json"
        assert log_file.exists()

        with open(log_file) as f:
            logs = json.load(f)

        matching = [
            entry for entry in logs if entry["question"] == "dotaz pro JSON log"
        ]
        assert len(matching) >= 1
