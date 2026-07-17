from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from src.ingestion.base import metadata_for_path
from src.schemas import Document, DocumentElement


class WordIngestor:
    """DOCX pipeline with python-docx extraction and stdlib XML fallback."""

    def ingest(self, path: Path) -> Document:
        metadata = metadata_for_path(path)
        elements = self._extract_with_python_docx(path)
        if not elements:
            elements = self._extract_with_zip_xml(path)
        return Document(metadata=metadata, elements=elements)

    def _extract_with_python_docx(self, path: Path) -> list[DocumentElement]:
        try:
            import docx
        except ImportError:
            return []

        document = docx.Document(path)
        elements: list[DocumentElement] = []
        heading_stack: list[str] = []
        for index, paragraph in enumerate(document.paragraphs):
            text = paragraph.text.strip()
            if not text:
                continue
            style = paragraph.style.name if paragraph.style else ""
            if style.lower().startswith("heading"):
                heading_stack = [text]
                element_type = "heading"
            elif style.lower().startswith("list"):
                element_type = "list_item"
            else:
                element_type = "paragraph"
            elements.append(
                DocumentElement(
                    text=text,
                    element_type=element_type,
                    metadata={"paragraph": index, "heading": " > ".join(heading_stack), "source": str(path)},
                )
            )
        for table_index, table in enumerate(document.tables, start=1):
            rows = []
            for row in table.rows:
                rows.append(" | ".join(cell.text.strip() for cell in row.cells))
            elements.append(
                DocumentElement(
                    text="\n".join(rows),
                    element_type="table",
                    metadata={"table": table_index, "source": str(path)},
                )
            )
        return elements

    def _extract_with_zip_xml(self, path: Path) -> list[DocumentElement]:
        namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        try:
            with zipfile.ZipFile(path) as archive:
                xml = archive.read("word/document.xml")
        except (KeyError, zipfile.BadZipFile):
            return []
        root = ElementTree.fromstring(xml)
        elements: list[DocumentElement] = []
        for index, paragraph in enumerate(root.findall(".//w:p", namespace)):
            parts = [node.text or "" for node in paragraph.findall(".//w:t", namespace)]
            text = re.sub(r"\s+", " ", "".join(parts)).strip()
            if text:
                elements.append(
                    DocumentElement(
                        text=text,
                        element_type="paragraph",
                        metadata={"paragraph": index, "source": str(path), "parser": "zip_xml"},
                    )
                )
        return elements

