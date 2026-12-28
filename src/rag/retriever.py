"""Find the passages of the knowledge base that can answer a question."""

from __future__ import annotations

import re
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document


def add_label(question: str, predicted_label: str | None) -> str:
    """Put the predicted class before the question, as separate words ("Annual Crop").

    The documents never write "AnnualCrop" in one word, so the raw label is poorly matched.
    """
    if not predicted_label:
        return question
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", predicted_label)
    return f"{words}. {question}"


def retrieve(
    store: Chroma, question: str, predicted_label: str | None, config: dict[str, Any]
) -> list[Document]:
    """Return the most relevant passages, or nothing if the question is off topic.

    Args:
        store: Vector store built by ``src.rag.ingest``.
        question: User question.
        predicted_label: Class predicted for the user's image, if any.
        config: ``rag`` section of the config.

    Returns:
        At most ``top_k`` passages, the closest first.
    """
    # The threshold looks at the question alone: "Forest" must not save an off-topic question.
    best = store.similarity_search_with_relevance_scores(question, k=1)
    if not best or best[0][1] < config["min_similarity"]:
        return []
    return store.similarity_search(add_label(question, predicted_label), k=config["top_k"])
