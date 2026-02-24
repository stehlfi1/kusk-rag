"""Management command to index all PDFs in the data/ directory."""

import hashlib
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand
from django.utils import timezone

from documents.events import emit_documents_updated, emit_status_changed
from documents.indexer import _file_hash, index_directory
from documents.models import Document, IndexRun


def _compute_data_fingerprint(data_dir: Path) -> str:
    """Hash sorted (filename, content_hash) pairs to detect changes."""
    pdf_files = sorted(data_dir.glob("*.pdf"))
    parts = [f"{p.name}:{_file_hash(p)}" for p in pdf_files]
    return hashlib.md5("|".join(parts).encode()).hexdigest()


class Command(BaseCommand):
    help = "Index all PDF documents from the data/ directory into ChromaDB"

    def add_arguments(self, parser):
        parser.add_argument(
            "--force",
            action="store_true",
            help="Force re-index even if data hasn't changed",
        )

    def handle(self, *args, **options):
        data_dir = Path(settings.DATA_DIR)
        if not data_dir.exists():
            self.stderr.write(self.style.ERROR(f"Data directory not found: {data_dir}"))
            return

        pdf_files = list(data_dir.glob("*.pdf"))
        self.stdout.write(f"Found {len(pdf_files)} PDF files in {data_dir}")

        if not pdf_files:
            self.stdout.write("No PDFs to index.")
            return

        fingerprint = _compute_data_fingerprint(data_dir)

        if not options["force"]:
            last_ok = IndexRun.objects.filter(
                status="completed", fingerprint=fingerprint
            ).first()
            if last_ok:
                self.stdout.write(
                    self.style.SUCCESS(
                        f"Data unchanged (fingerprint {fingerprint[:8]}...), skipping. "
                        f"Use --force to re-index."
                    )
                )
                return

        doc_count = Document.objects.filter(indexed=True).count()
        run = IndexRun.objects.create(status="running", fingerprint=fingerprint)
        emit_status_changed("running", doc_count)

        try:
            result = index_directory(data_dir)
            run.status = "completed"
            run.documents_count = result["total_documents"]
            run.chunks_count = result["total_chunks"]
            run.completed_at = timezone.now()
            run.save()

            emit_status_changed("completed", result["total_documents"])
            emit_documents_updated()

            self.stdout.write(
                self.style.SUCCESS(
                    f"Indexed {result['total_documents']} documents, "
                    f"{result['total_chunks']} chunks"
                )
            )
        except Exception as e:
            run.status = "failed"
            run.error = str(e)
            run.completed_at = timezone.now()
            run.save()

            emit_status_changed("failed", 0, error=str(e))

            self.stderr.write(self.style.ERROR(f"Indexing failed: {e}"))
