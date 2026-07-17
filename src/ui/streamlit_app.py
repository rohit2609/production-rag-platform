from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import ConfigurationError, Settings
from src.llm import RAGGenerator
from src.retrieval import RAGPipeline


st.set_page_config(page_title="Enterprise RAG Platform", layout="wide")
st.title("Enterprise RAG Platform")


@st.cache_resource
def load_settings() -> Settings:
    return Settings.from_env(validate_openai=False)


try:
    settings = load_settings()
except ConfigurationError as exc:
    st.error(str(exc))
    st.stop()

left, right = st.columns([0.32, 0.68])
with left:
    uploaded = st.file_uploader("Upload document", type=["pdf", "docx", "xlsx", "csv"])
    if uploaded:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        destination = settings.data_dir / uploaded.name
        destination.write_bytes(uploaded.getbuffer())
        pipeline = RAGPipeline(settings)
        chunks = pipeline.ingest_path(destination)
        pipeline.vector_store.save()
        st.success(f"Indexed {len(chunks)} chunks from {uploaded.name}")

    if st.button("Reindex data directory"):
        count = RAGPipeline(settings).index_data_dir()
        st.success(f"Indexed {count} documents")

    st.subheader("Documents")
    for path in sorted(Path(settings.data_dir).glob("*")):
        if path.is_file():
            st.caption(path.name)

with right:
    question = st.chat_input("Ask a question about indexed enterprise documents")
    if "history" not in st.session_state:
        st.session_state.history = []
    for role, content in st.session_state.history:
        st.chat_message(role).write(content)
    if question:
        st.session_state.history.append(("user", question))
        st.chat_message("user").write(question)
        pipeline = RAGPipeline(settings)
        results = pipeline.retrieve(question)
        with st.expander("Retrieved chunks", expanded=True):
            for result in results:
                st.markdown(f"**Score:** `{result.score:.3f}` | **Source:** `{result.chunk.metadata.get('document')}`")
                st.write(result.chunk.text[:1200])
        generator = RAGGenerator(settings)
        answer = generator.generate(question, results)
        st.session_state.history.append(("assistant", answer.answer))
        st.chat_message("assistant").write(answer.answer)
        st.json(answer.citations)

