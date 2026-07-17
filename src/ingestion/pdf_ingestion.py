from __future__ import annotations

from pathlib import Path

from src.ingestion.base import metadata_for_path
from src.schemas import Document, DocumentElement


class PDFIngestor:
    """PDF pipeline with pdfplumber primary extraction and PyMuPDF fallback."""

    def ingest(self, path: Path) -> Document:
        metadata = metadata_for_path(path)
        elements = self._extract_with_pdfplumber(path)
        if not elements:
            elements = self._extract_with_pymupdf(path)
        if not elements:
            elements.append(
                DocumentElement(
                    text="[OCR fallback required: no extractable text detected]",
                    element_type="ocr_placeholder",
                    metadata={"page": None, "source": str(path), "ocr_required": True},
                )
            )
        return Document(metadata=metadata, elements=elements)

    def _extract_with_pdfplumber(self, path: Path) -> list[DocumentElement]:
        try:
            import pdfplumber
        except ImportError:
            return []

        elements: list[DocumentElement] = []
        with pdfplumber.open(path) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                text = page.extract_text(layout=True) or ""
                clean_lines = self._remove_repeated_headers_footers(text.splitlines())
                page_text = "\n".join(clean_lines).strip()
                if page_text:
                    elements.append(
                        DocumentElement(
                            text=page_text,
                            element_type="page_text",
                            metadata={"page": page_number, "source": str(path)},
                        )
                    )
                for table_index, table in enumerate(page.extract_tables() or [], start=1):
                    rows = [" | ".join("" if cell is None else str(cell) for cell in row) for row in table]
                    table_text = "\n".join(rows).strip()
                    if table_text:
                        elements.append(
                            DocumentElement(
                                text=table_text,
                                element_type="table",
                                metadata={
                                    "page": page_number,
                                    "table": table_index,
                                    "source": str(path),
                                },
                            )
                        )
        return elements

    def _extract_with_pymupdf(self, path: Path) -> list[DocumentElement]:
        try:
            import fitz
        except ImportError:
            return []

        elements: list[DocumentElement] = []
        with fitz.open(path) as pdf:
            for page_index in range(pdf.page_count):
                page = pdf.load_page(page_index)
                text = page.get_text("text").strip()
                if text:
                    elements.append(
                        DocumentElement(
                            text=text,
                            element_type="page_text",
                            metadata={"page": page_index + 1, "source": str(path)},
                        )
                    )
        return elements

    def _remove_repeated_headers_footers(self, lines: list[str]) -> list[str]:
        if len(lines) <= 4:
            return lines
        trimmed = [line.rstrip() for line in lines if line.strip()]
        return trimmed[1:-1] if len(trimmed) > 4 else trimmed

