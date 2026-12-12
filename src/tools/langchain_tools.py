"""LangChain StructuredTools wrapping team components."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import StructuredTool
from PIL import Image

from src.data.classes import CLASSES
from src.interfaces import Prediction
from src.tools.classify_tools import classify_baseline, classify_dl
from src.tools.component_status import (
    status_baseline,
    status_dl,
    status_generative,
    status_rag,
)
from src.tools.generate_tool import generate_images
from src.tools.rag_tool import ask_knowledge_base
from src.tools.session import get_tool_session


def _prediction_payload(pred: Prediction, *, is_stub: bool) -> dict[str, Any]:
    return {
        "model": pred.model,
        "label": pred.label,
        "confidence": pred.confidence,
        "probs": pred.probs,
        "backend": "stub" if is_stub else "real",
    }


def _parse_prediction(payload: str | dict[str, Any]) -> tuple[Prediction, bool]:
    data = json.loads(payload) if isinstance(payload, str) else payload
    pred = Prediction(
        model=data["model"],
        label=data["label"],
        confidence=float(data["confidence"]),
        probs=dict(data["probs"]),
    )
    is_stub = data.get("backend") == "stub"
    return pred, is_stub


def build_langchain_tools(
    *,
    image: Image.Image | None = None,
) -> list[StructuredTool]:
    """Build LangChain tools; bind ``image`` on the session when provided."""
    if image is not None:
        get_tool_session().image = image.convert("RGB")

    def baseline_classify() -> str:
        session = get_tool_session()
        if session.image is None:
            raise ValueError("Aucune image dans la session LangChain.")
        pred = classify_baseline(session.image)
        return json.dumps(
            _prediction_payload(pred, is_stub=status_baseline().is_stub),
            ensure_ascii=False,
        )

    def dl_classify() -> str:
        session = get_tool_session()
        if session.image is None:
            raise ValueError("Aucune image dans la session LangChain.")
        pred = classify_dl(session.image)
        return json.dumps(
            _prediction_payload(pred, is_stub=status_dl().is_stub),
            ensure_ascii=False,
        )

    def baseline_classify_path(image_path: str) -> str:
        session = get_tool_session()
        session.image = Image.open(image_path).convert("RGB")
        return baseline_classify()

    def dl_classify_path(image_path: str) -> str:
        session = get_tool_session()
        session.image = Image.open(image_path).convert("RGB")
        return dl_classify()

    def classify_generated_image() -> str:
        """Classify the next image queued after generation (session ``generated_images``)."""
        session = get_tool_session()
        if not session.generated_images:
            raise ValueError("Aucune image générée en attente de classification.")
        session.image = session.generated_images.pop(0)
        return baseline_classify()

    def classify_generated_image_dl() -> str:
        session = get_tool_session()
        if not session.generated_images:
            raise ValueError("Aucune image générée en attente de classification.")
        session.image = session.generated_images.pop(0)
        return dl_classify()

    valid = ", ".join(CLASSES)

    def generate_tool(label: str, n: int = 4, seed: int = 42) -> str:
        result = generate_images(label=label, n=n, seed=seed)
        session = get_tool_session()
        session.last_generation = result
        session.generated_images = list(result.images)
        return json.dumps(
            {
                "label": result.label,
                "seed": result.seed,
                "prompt": result.prompt,
                "count": len(result.images),
                "backend": "stub" if status_generative().is_stub else "real",
            },
            ensure_ascii=False,
        )

    def rag_tool(question: str, predicted_label: str = "") -> str:
        label = predicted_label.strip() or None
        ans = ask_knowledge_base(question, predicted_label=label)
        rag_st = status_rag()
        return json.dumps(
            {
                "answer": ans.answer,
                "sources": ans.sources,
                "insufficient_evidence": ans.insufficient_evidence,
                "backend": "stub" if rag_st.is_stub else "real",
            },
            ensure_ascii=False,
        )

    if image is not None or get_tool_session().image is not None:
        classify_tools = [
            StructuredTool.from_function(
                func=baseline_classify,
                name="classify_baseline",
                description="Classify the session satellite image with the scikit-learn baseline.",
            ),
            StructuredTool.from_function(
                func=dl_classify,
                name="classify_dl",
                description="Classify the session satellite image with the PyTorch model.",
            ),
            StructuredTool.from_function(
                func=classify_generated_image,
                name="classify_generated_baseline",
                description="Classify the next generated image (baseline), after generate_images.",
            ),
            StructuredTool.from_function(
                func=classify_generated_image_dl,
                name="classify_generated_dl",
                description="Classify the next generated image (DL), after generate_images.",
            ),
        ]
    else:
        classify_tools = [
            StructuredTool.from_function(
                func=baseline_classify_path,
                name="classify_baseline",
                description="Classify a satellite image from a file path (RGB, EuroSAT).",
            ),
            StructuredTool.from_function(
                func=dl_classify_path,
                name="classify_dl",
                description="Classify a satellite image from a file path with the DL model.",
            ),
        ]

    return [
        *classify_tools,
        StructuredTool.from_function(
            func=generate_tool,
            name="generate_images",
            description=f"Generate synthetic 64x64 RGB EuroSAT images. Valid labels: {valid}.",
        ),
        StructuredTool.from_function(
            func=rag_tool,
            name="ask_knowledge_base",
            description=(
                "Answer a land-cover / Sentinel-2 question using the RAG knowledge base. "
                "Optionally pass predicted_label from classification."
            ),
        ),
    ]


def tool_catalog() -> dict[str, str]:
    """Names and descriptions for documentation / report."""
    return {t.name: t.description for t in build_langchain_tools()}


def tools_by_name(tools: list[StructuredTool]) -> dict[str, StructuredTool]:
    return {tool.name: tool for tool in tools}


def invoke_tool(
    tools: dict[str, StructuredTool], name: str, args: dict[str, Any] | None = None
) -> Any:
    """Call a LangChain tool by name (orchestration entry point)."""
    payload = tools[name].invoke(args or {})
    if isinstance(payload, str):
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return payload
    return payload


def prediction_from_tool_output(data: dict[str, Any]) -> tuple[Prediction, bool]:
    return _parse_prediction(data)
