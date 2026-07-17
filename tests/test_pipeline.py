from __future__ import annotations

from src.retrieval import RAGPipeline


def test_pipeline_indexes_persists_and_retrieves(sample_files, offline_settings):
    offline_settings.data_dir.mkdir(exist_ok=True)
    pipeline = RAGPipeline(offline_settings)
    count = pipeline.index_data_dir()
    assert count == 4
    assert (offline_settings.vector_dir / "index.json").exists()

    results = pipeline.retrieve("Which documents mention MFA?", top_k=3)
    assert results
    assert any("MFA" in result.chunk.text for result in results)

