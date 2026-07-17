from __future__ import annotations

from pathlib import Path

from src.ingestion.base import metadata_for_path
from src.schemas import Document, DocumentElement


class ExcelIngestor:
    """XLSX pipeline preserving sheet, cell, header, and row metadata."""

    def ingest(self, path: Path) -> Document:
        try:
            import openpyxl
        except ImportError as exc:
            raise RuntimeError("openpyxl is required for XLSX ingestion") from exc

        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        metadata = metadata_for_path(path)
        elements: list[DocumentElement] = []
        for sheet in workbook.worksheets:
            rows = list(sheet.iter_rows(values_only=True))
            if not rows:
                continue
            headers = self._detect_headers(rows)
            for row_index, row in enumerate(rows, start=1):
                values = ["" if value is None else str(value) for value in row]
                if not any(values):
                    continue
                row_metadata = {
                    "sheet": sheet.title,
                    "row": row_index,
                    "headers": headers,
                    "source": str(path),
                }
                if headers and row_index > 1:
                    row_metadata["record"] = {
                        headers[i]: values[i] for i in range(min(len(headers), len(values))) if headers[i]
                    }
                elements.append(
                    DocumentElement(
                        text=" | ".join(values),
                        element_type="spreadsheet_row",
                        metadata=row_metadata,
                    )
                )
        workbook.close()
        return Document(metadata=metadata, elements=elements)

    def _detect_headers(self, rows: list[tuple[object, ...]]) -> list[str]:
        first = rows[0]
        non_empty = [cell for cell in first if cell is not None]
        if non_empty and sum(isinstance(cell, str) for cell in non_empty) >= max(1, len(non_empty) // 2):
            return ["" if cell is None else str(cell) for cell in first]
        return []

