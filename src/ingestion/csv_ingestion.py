from __future__ import annotations

import csv
from pathlib import Path

from src.ingestion.base import metadata_for_path
from src.schemas import Document, DocumentElement


class CSVIngestor:
    """CSV pipeline with delimiter detection and streaming row metadata."""

    def ingest(self, path: Path) -> Document:
        metadata = metadata_for_path(path)
        elements: list[DocumentElement] = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            sample = handle.read(4096)
            handle.seek(0)
            dialect = csv.Sniffer().sniff(sample) if sample.strip() else csv.excel
            has_header = csv.Sniffer().has_header(sample) if sample.strip() else False
            reader = csv.reader(handle, dialect)
            headers = next(reader, []) if has_header else []
            for row_index, row in enumerate(reader, start=2 if has_header else 1):
                if not any(cell.strip() for cell in row):
                    continue
                record = {
                    headers[i]: self._typed_value(row[i])
                    for i in range(min(len(headers), len(row)))
                    if headers[i]
                }
                elements.append(
                    DocumentElement(
                        text=" | ".join(row),
                        element_type="csv_row",
                        metadata={
                            "row": row_index,
                            "headers": headers,
                            "record": record,
                            "delimiter": dialect.delimiter,
                            "source": str(path),
                        },
                    )
                )
        return Document(metadata=metadata, elements=elements)

    def _typed_value(self, value: str) -> object:
        value = value.strip()
        if value == "":
            return None
        for caster in (int, float):
            try:
                return caster(value)
            except ValueError:
                continue
        lowered = value.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        return value

