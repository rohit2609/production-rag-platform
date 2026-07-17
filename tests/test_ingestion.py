from __future__ import annotations

from src.ingestion import DocumentDiscovery, IngestionRouter


def test_document_discovery_categorizes_supported_files(sample_files):
    discovered = DocumentDiscovery(sample_files["csv"].parent).scan()
    extensions = {metadata.extension for metadata in discovered}
    assert extensions == {".csv", ".docx", ".xlsx", ".pdf"}
    assert all(metadata.document_id for metadata in discovered)


def test_each_ingestion_pipeline_extracts_content(sample_files):
    router = IngestionRouter()
    expectations = {
        "csv": "MFA",
        "docx": "privileged systems",
        "xlsx": "Payment Gateway",
        "pdf": "incident response",
    }
    for key, expected in expectations.items():
        document = router.ingest(sample_files[key])
        assert expected in document.text
        assert document.metadata.extension == f".{key}"

