"""Integration tests for document indexing — real PDFs, real ChromaDB."""

from pathlib import Path

import chromadb
import pytest
from django.conf import settings


@pytest.mark.django_db
class TestIndexing:
    """Test full indexing pipeline with isolated ChromaDB."""

    def test_full_indexing_pipeline(self, tmp_path):
        """Index all PDFs, verify Django records, ChromaDB chunks, metadata, and reindex idempotency."""
        from documents.indexer import index_directory
        from documents.models import Document

        chroma_dir = tmp_path / "chroma"
        data_dir = Path(settings.DATA_DIR)
        pdf_count = len(list(data_dir.glob("*.pdf")))

        # --- First index ---
        result = index_directory(data_dir, chroma_persist_dir=chroma_dir)
        assert result["total_documents"] == pdf_count
        assert result["total_chunks"] > 0

        # Django records created
        docs = Document.objects.filter(indexed=True)
        assert docs.count() == pdf_count
        for doc in docs:
            assert doc.page_count > 0
            assert doc.indexed_at is not None

        # ChromaDB populated
        client = chromadb.PersistentClient(path=str(chroma_dir))
        collection = client.get_collection("documents")
        assert collection.count() == result["total_chunks"]

        # Chunks have correct metadata
        sample = collection.get(limit=10, include=["metadatas", "documents"])
        for i, meta in enumerate(sample["metadatas"]):
            assert "filename" in meta, f"Chunk {i} missing filename"
            assert "page_number" in meta, f"Chunk {i} missing page_number"
            assert meta["filename"].endswith(".pdf")
            assert sample["documents"][i].strip() != ""

        # All source filenames present in chunks
        all_meta = collection.get(include=["metadatas"])
        indexed_filenames = {m["filename"] for m in all_meta["metadatas"]}
        expected_filenames = {p.name for p in data_dir.glob("*.pdf")}
        assert indexed_filenames == expected_filenames

        # --- Reindex is idempotent ---
        result2 = index_directory(data_dir, chroma_persist_dir=chroma_dir)
        assert result2["total_chunks"] == result["total_chunks"]
        assert collection.count() == result["total_chunks"]
