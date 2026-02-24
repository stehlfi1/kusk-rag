import os
from pathlib import Path

import django
import fitz
import pytest

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
django.setup()


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: LLM-dependent tests (run with --run-slow)"
    )


def pytest_addoption(parser):
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Run slow LLM-dependent tests",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip_slow = pytest.mark.skip(reason="needs --run-slow option to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture(scope="session")
def indexed_chroma_dir(tmp_path_factory, django_db_blocker):
    """Index all PDFs once into a session-scoped temp ChromaDB (slow, runs once)."""
    chroma_dir = tmp_path_factory.mktemp("chroma")
    with django_db_blocker.unblock():
        from django.conf import settings

        from documents.indexer import index_directory

        index_directory(Path(settings.DATA_DIR), chroma_persist_dir=chroma_dir)
    return str(chroma_dir)


@pytest.fixture()
def populated_documents():
    """Create Django Document records (fast — just PDF page counts, no embedding)."""
    from django.conf import settings
    from django.utils import timezone

    from documents.models import Document

    for pdf_path in sorted(Path(settings.DATA_DIR).glob("*.pdf")):
        doc = fitz.open(str(pdf_path))
        Document.objects.create(
            filename=pdf_path.name,
            page_count=len(doc),
            indexed=True,
            indexed_at=timezone.now(),
        )
        doc.close()
