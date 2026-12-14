"""Knowledge base question tool for the orchestrator."""

from __future__ import annotations

import logging

from src.interfaces import RagAnswer
from src.tools._loaders import get_rag_system

logger = logging.getLogger(__name__)


def ask_knowledge_base(question: str, predicted_label: str | None = None) -> RagAnswer:
    """Answer a question from the knowledge base.

    Args:
        question: User question.
        predicted_label: Class predicted for the user's image, if any.

    Returns:
        RAG answer with sources.
    """
    question = (question or "").strip()
    if not question:
        return RagAnswer(
            answer="Veuillez saisir une question.",
            sources=[],
            insufficient_evidence=True,
        )
    try:
        return get_rag_system().ask(question, predicted_label=predicted_label)
    except Exception as exc:
        logger.exception("ask_knowledge_base failed")
        return RagAnswer(
            answer=f"Le système RAG n'a pas pu répondre : {exc}",
            sources=[],
            insufficient_evidence=True,
        )


def format_rag_answer(answer: RagAnswer) -> str:
    """Markdown for scenario C."""
    lines = [answer.answer, ""]
    if answer.insufficient_evidence:
        lines.append("_Les documents récupérés ne suffisent pas pour conclure avec certitude._")
    if answer.sources:
        lines.append("**Sources :**")
        for src in answer.sources:
            lines.append(f"- `{src}`")
    return "\n".join(lines)
