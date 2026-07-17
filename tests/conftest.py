from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from src.config import Settings


@pytest.fixture()
def offline_settings(tmp_path: Path) -> Settings:
    return Settings(
        openai_api_key=None,
        openai_model=None,
        openai_embedding_model=None,
        openai_base_url=None,
        allow_local_embeddings=True,
        data_dir=tmp_path / "data",
        vector_dir=tmp_path / "vector_db",
        output_dir=tmp_path / "outputs",
    )


@pytest.fixture()
def sample_files(tmp_path: Path) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_path = data_dir / "controls.csv"
    csv_path.write_text("control,owner,status\nMFA,Security,active\nBackups,IT,active\n")
    docx_path = data_dir / "policy.docx"
    create_minimal_docx(docx_path, ["Access policy", "Employees must use MFA for privileged systems."])
    xlsx_path = data_dir / "inventory.xlsx"
    create_xlsx(xlsx_path)
    pdf_path = data_dir / "handbook.pdf"
    create_pdf(pdf_path)
    return {"csv": csv_path, "docx": docx_path, "xlsx": xlsx_path, "pdf": pdf_path}


def create_minimal_docx(path: Path, paragraphs: list[str]) -> None:
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        + "".join(f"<w:p><w:r><w:t>{paragraph}</w:t></w:r></w:p>" for paragraph in paragraphs)
        + "</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr("word/document.xml", document_xml)


def create_xlsx(path: Path) -> None:
    import openpyxl

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Assets"
    sheet.append(["asset", "owner", "criticality"])
    sheet.append(["Payment Gateway", "Finance", "high"])
    sheet.append(["HR Portal", "People", "medium"])
    workbook.save(path)


def create_pdf(path: Path) -> None:
    import fitz

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Enterprise incident response handbook. Severity one incidents require escalation.")
    document.save(path)
    document.close()

