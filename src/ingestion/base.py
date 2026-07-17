from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Protocol

from src.schemas import Document, DocumentMetadata, document_id_for_path


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".csv"}


class Ingestor(Protocol):
    def ingest(self, path: Path) -> Document:
        ...


class DocumentDiscovery:
    def __init__(self, data_dir: Path | str = "data") -> None:
        self.data_dir = Path(data_dir)

    def scan(self) -> list[DocumentMetadata]:
        documents: list[DocumentMetadata] = []
        if not self.data_dir.exists():
            return documents
        for path in sorted(self.data_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                documents.append(metadata_for_path(path))
        return documents


def metadata_for_path(path: Path) -> DocumentMetadata:
    stat = path.stat()
    return DocumentMetadata(
        document_id=document_id_for_path(path),
        filename=path.name,
        extension=path.suffix.lower(),
        file_size=stat.st_size,
        created_at=datetime.fromtimestamp(stat.st_ctime),
        modified_at=datetime.fromtimestamp(stat.st_mtime),
        source_path=str(path),
    )


class IngestionRouter:
    def __init__(self) -> None:
        from src.ingestion.csv_ingestion import CSVIngestor
        from src.ingestion.excel_ingestion import ExcelIngestor
        from src.ingestion.pdf_ingestion import PDFIngestor
        from src.ingestion.word_ingestion import WordIngestor

        self._ingestors: dict[str, Ingestor] = {
            ".pdf": PDFIngestor(),
            ".docx": WordIngestor(),
            ".xlsx": ExcelIngestor(),
            ".csv": CSVIngestor(),
        }

    def ingest(self, path: Path | str) -> Document:
        file_path = Path(path)
        extension = file_path.suffix.lower()
        if extension not in self._ingestors:
            raise ValueError(f"Unsupported file type: {extension}")
        return self._ingestors[extension].ingest(file_path)

