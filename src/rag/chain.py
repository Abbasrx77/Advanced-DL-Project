"""RAG chain answering questions from the knowledge base (implements ``interfaces.RagSystem``)."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import ollama
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from src.interfaces import RagAnswer
from src.rag.ingest import open_vector_store
from src.rag.retriever import retrieve

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Tu réponds à des questions sur l'occupation des sols, EuroSAT et Sentinel-2.
Règles :
- Utilise uniquement les passages numérotés. N'ajoute aucune connaissance extérieure.
- reponse : une à trois phrases complètes en français, même si les passages sont en anglais.
- passages_utilises : les numéros des passages qui contiennent la réponse.
- preuves_insuffisantes : true si les passages ne répondent pas à la question posée, par exemple
  s'ils parlent d'un autre satellite, d'un autre lieu ou d'un autre sujet."""

INSUFFICIENT = (
    "Preuves insuffisantes : les documents ne permettent pas de répondre à cette question."
)
OLLAMA_DOWN = (
    "Le modèle de langage ne répond pas. Vérifiez qu'Ollama est lancé et que les modèles de "
    "`configs/default.yaml` sont installés (`ollama list`)."
)
BAD_JSON = "Le modèle a renvoyé une réponse illisible. Reposez la question ou reformulez-la."


class LLMAnswer(BaseModel):
    """JSON that the LLM must return, in this order.

    The LLM writes the answer first, then judges it: in our tests, asking for the judgement
    first gave answers saying "the passages do not mention it" but marked as supported.
    """

    reponse: str
    passages_utilises: list[int]
    preuves_insuffisantes: bool


def format_passages(passages: list[Document]) -> str:
    """Number the passages and show which EuroSAT class each one describes."""
    blocks = []
    for number, passage in enumerate(passages, start=1):
        label = passage.metadata["classes"]
        # Documents about all the classes (or none) do not describe one class in particular.
        note = f" (classe EuroSAT : {label})" if label and "," not in label else ""
        blocks.append(f"[{number}]{note} {passage.page_content}")
    return "\n\n".join(blocks)


class RagPipeline:
    """Retriever + local LLM (Ollama).

    Args:
        config: Project configuration.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config["rag"]
        self.store = open_vector_store(config)
        if not self.store.get(limit=1)["ids"]:
            raise RuntimeError("base vectorielle vide : lancez `python -m src.rag.ingest`")
        self.llm = ChatOllama(
            model=self.config["llm_model"],
            temperature=self.config["temperature"],
            num_ctx=self.config["num_ctx"],
            num_predict=self.config["max_answer_tokens"],
            format=LLMAnswer.model_json_schema(),  # Ollama can only write JSON of this form
        )

    def ask(self, question: str, predicted_label: str | None = None) -> RagAnswer:
        """Answer a question using only the retrieved documents.

        Args:
            question: User question.
            predicted_label: Class predicted for the user's image, if any.

        Returns:
            Answer, cited sources, and whether the evidence was insufficient.
        """
        try:
            passages = retrieve(self.store, question, predicted_label, self.config)
            if not passages:
                return RagAnswer(INSUFFICIENT, sources=[], insufficient_evidence=True)
            result = self._call_llm(question, predicted_label, passages)
        except ValidationError:
            logger.exception("Invalid JSON from the LLM")
            return RagAnswer(BAD_JSON, sources=[], insufficient_evidence=True)
        except (ConnectionError, httpx.HTTPError, ollama.ResponseError):
            logger.exception("Ollama is not available")
            return RagAnswer(OLLAMA_DOWN, sources=[], insufficient_evidence=True)

        # Keep only the numbers that exist, then remove duplicates while keeping the order.
        used = [passages[n - 1] for n in result.passages_utilises if 1 <= n <= len(passages)]
        sources = list(dict.fromkeys(passage.metadata["source"] for passage in used))
        # An answer that cites no passage is not supported by the documents.
        if result.preuves_insuffisantes or not sources:
            return RagAnswer(INSUFFICIENT, sources=[], insufficient_evidence=True)
        return RagAnswer(result.reponse, sources=sources, insufficient_evidence=False)

    def _call_llm(
        self, question: str, predicted_label: str | None, passages: list[Document]
    ) -> LLMAnswer:
        """Send the question and the passages to the LLM and read its JSON."""
        prompt = f"Passages :\n{format_passages(passages)}\n\n"
        if predicted_label:
            prompt += f"Classe prédite pour l'image de l'utilisateur : {predicted_label}\n"
        prompt += f"Question : {question}"
        reply = self.llm.invoke([("system", SYSTEM_PROMPT), ("human", prompt)])
        return LLMAnswer.model_validate_json(reply.content)
