"""Tests of the RAG ingestion. They need neither Ollama nor the network."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from src.config import load_config
from src.rag import ingest

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "knowledge_base" / "raw"


@pytest.fixture(scope="module")
def chunks():
    """Chunks of the versioned documents, split with the project configuration."""
    return ingest.split_documents(ingest.load_documents(RAW_DIR), load_config()["rag"])


def test_every_raw_document_is_listed_in_sources():
    sources = (ROOT / "knowledge_base" / "sources.md").read_text(encoding="utf-8")
    assert all(f"`{path.name}`" in sources for path in RAW_DIR.glob("*.md"))


def test_unfinished_documents_are_skipped(tmp_path):
    header = "---\ntitle: T\nurl: u\nclasses: [Forest]\n---\n\n# T\n\n"
    (tmp_path / "done.md").write_text(header + "Texte.", encoding="utf-8")
    (tmp_path / "draft.md").write_text(header + "<!-- À rédiger : x -->", encoding="utf-8")
    documents = ingest.load_documents(tmp_path)
    assert [d.metadata["source"] for d in documents] == ["done"]
    assert documents[0].page_content == "Texte."
    assert documents[0].metadata["classes"] == "Forest"


def test_chunks_have_a_bounded_size_and_unique_ids(chunks):
    limit = load_config()["rag"]["chunk_size"] + 200  # the titles are added after the cut
    assert all(len(c.page_content) <= limit for c in chunks)
    assert all(c.page_content.startswith(c.metadata["title"]) for c in chunks)
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_no_chunk_contains_only_titles(chunks):
    for chunk in chunks:
        lines = chunk.page_content.splitlines()[1:]  # the first line is the document title
        assert any(line.strip() and not line.startswith("## ") for line in lines)


def test_ndvi_formula_stays_with_its_explanation(chunks):
    found = [c.page_content for c in chunks if "NDVI = (NIR − Red) / (NIR + Red)" in c.page_content]
    assert found
    assert "where Red and NIR stand for the spectral reflectance" in found[0]


def test_exclusion_lists_always_keep_their_title(chunks):
    # "strawberry plantations" are excluded from the fruit tree class: the chunk must say so.
    found = [c for c in chunks if "strawberry plantations" in c.page_content]
    assert found
    assert all("This class is not applicable for" in c.page_content for c in found)


def test_ingestion_continues_without_the_paper(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    config = load_config()
    config["paths"]["knowledge_base"] = str(tmp_path)
    assert ingest.load_paper(config) == []


def test_rebuilding_the_store_does_not_duplicate_chunks(chunks, tmp_path, monkeypatch):
    fake = DeterministicFakeEmbedding(size=8)
    monkeypatch.setattr(ingest, "OllamaEmbeddings", lambda **kwargs: fake)
    config = load_config()
    config["rag"]["chroma_dir"] = str(tmp_path)
    ingest.build_vector_store(chunks, config)
    ingest.build_vector_store(chunks[:10], config)  # as if documents had been removed
    assert len(ingest.open_vector_store(config).get()["ids"]) == 10
