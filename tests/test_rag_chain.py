"""Tests of the RAG retriever and chain, with a fake store and a fake LLM (no Ollama needed)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from src.config import load_config
from src.interfaces import RagSystem
from src.rag import chain
from src.rag.retriever import add_label


class FakeStore:
    """Returns three passages and a fixed similarity, and remembers the queries."""

    def __init__(self, similarity: float = 0.6) -> None:
        self.similarity = similarity
        self.queries = []
        self.passages = [
            Document(page_content=f"texte {i}", metadata={"source": source, "classes": "Forest"})
            for i, source in enumerate(["clc_311", "clc_311", "ndvi"])
        ]

    def get(self, limit: int) -> dict:
        return {"ids": ["clc_311#0"]}

    def similarity_search_with_relevance_scores(self, query: str, k: int) -> list:
        self.queries.append(query)
        return [(self.passages[0], self.similarity)]

    def similarity_search(self, query: str, k: int) -> list[Document]:
        self.queries.append(query)
        return self.passages[:k]


class FakeLLM:
    """Returns a fixed text, or raises an error, and counts the calls."""

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.prompts = []

    def invoke(self, messages: list) -> SimpleNamespace:
        self.prompts.append(messages[-1][1])
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(content=self.reply)


@pytest.fixture
def build(monkeypatch):
    """Build a RagPipeline around a fake store and a fake LLM."""

    def _build(reply, similarity: float = 0.6):
        store, llm = FakeStore(similarity), FakeLLM(reply)
        monkeypatch.setattr(chain, "open_vector_store", lambda config: store)
        monkeypatch.setattr(chain, "ChatOllama", lambda **kwargs: llm)
        return chain.RagPipeline(load_config()), store, llm

    return _build


def answer(passages: list[int], insufficient: bool = False) -> str:
    return json.dumps(
        {
            "reponse": "Une réponse.",
            "passages_utilises": passages,
            "preuves_insuffisantes": insufficient,
        }
    )


def test_pipeline_follows_the_interface(build):
    rag, _, _ = build(answer([1]))
    assert isinstance(rag, RagSystem)


def test_sources_are_the_passages_really_used(build):
    rag, _, _ = build(answer([2, 1, 3, 9]))  # 1 and 2 share a document, 9 does not exist
    result = rag.ask("Qu'est-ce qu'une forêt ?")
    assert result.sources == ["clc_311", "ndvi"]
    assert result.answer == "Une réponse."
    assert not result.insufficient_evidence


@pytest.mark.parametrize("reply", [answer([1], insufficient=True), answer([]), answer([9])])
def test_refusal_or_answer_without_source_is_insufficient(build, reply):
    rag, _, _ = build(reply)
    result = rag.ask("Quelle est la résolution de Landsat 9 ?")
    assert result.insufficient_evidence
    assert result.sources == []


def test_off_topic_question_never_reaches_the_llm(build):
    rag, store, llm = build(answer([1]), similarity=0.2)
    assert rag.ask("Une recette de crêpes ?", predicted_label="Forest").insufficient_evidence
    assert llm.prompts == []
    assert store.queries == ["Une recette de crêpes ?"]  # the label is not used by the threshold


def test_label_enriches_the_search_and_the_prompt(build):
    rag, store, llm = build(answer([1]))
    rag.ask("Que représente cette classe ?", predicted_label="AnnualCrop")
    assert store.queries[-1] == "Annual Crop. Que représente cette classe ?"
    assert "AnnualCrop" in llm.prompts[0]


@pytest.mark.parametrize("label", [None, ""])
def test_no_label_leaves_the_question_unchanged(label):
    assert add_label("Une question ?", label) == "Une question ?"


@pytest.mark.parametrize("reply", ["pas du JSON", '{"reponse": "Une réponse coup'])
def test_invalid_json_gives_a_clear_message(build, reply):
    rag, _, _ = build(reply)
    result = rag.ask("Qu'est-ce qu'une forêt ?")
    assert result.answer == chain.BAD_JSON
    assert result.insufficient_evidence


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Une phrase courte, sans point", "Une phrase courte, sans point"),  # under the limit
        ("Voir la classe 1.2.1 ici. Puis des champs de.", "Voir la classe 1.2.1 ici."),
        ("Des champs, des routes, des murs, des champs", "Des champs, des routes, des murs, des…"),
    ],
)
def test_answer_stopped_by_the_limit_ends_on_a_sentence(text, expected):
    assert chain.end_on_sentence(text, limit=40) == expected


def test_ollama_stopped_gives_a_clear_message(build):
    rag, _, _ = build(ConnectionError("connection refused"))
    result = rag.ask("Qu'est-ce qu'une forêt ?")
    assert result.answer == chain.OLLAMA_DOWN
    assert result.insufficient_evidence


def test_empty_store_is_reported_when_the_app_starts(monkeypatch):
    monkeypatch.setattr(
        chain, "open_vector_store", lambda config: SimpleNamespace(get=lambda limit: {"ids": []})
    )
    with pytest.raises(RuntimeError, match="src.rag.ingest"):
        chain.RagPipeline(load_config())
