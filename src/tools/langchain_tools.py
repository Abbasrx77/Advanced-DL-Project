"""LangChain tool definitions wrapping ``src.tools`` callables."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import StructuredTool
from PIL import Image

from src.data.classes import CLASSES
from src.tools.classify_tools import classify_baseline, classify_dl
from src.tools.generate_tool import generate_images
from src.tools.rag_tool import ask_knowledge_base


def _image_from_path(path: str) -> Image.Image:
    from pathlib import Path

    return Image.open(Path(path)).convert("RGB")


def build_langchain_tools(
    *,
    image: Image.Image | None = None,
) -> list[StructuredTool]:
    """Build tools for optional agent use.

    Classifiers need a PIL image in the orchestrator context; for LangChain agents,
    pass ``image_path`` or bind ``image`` via closure when calling classify tools.
    """
    tools: list[StructuredTool] = []

    def baseline_classify(image_path: str) -> str:
        pred = classify_baseline(_image_from_path(image_path))
        return json.dumps(
            {"model": pred.model, "label": pred.label, "confidence": pred.confidence},
            ensure_ascii=False,
        )

    def dl_classify(image_path: str) -> str:
        pred = classify_dl(_image_from_path(image_path))
        return json.dumps(
            {"model": pred.model, "label": pred.label, "confidence": pred.confidence},
            ensure_ascii=False,
        )

    if image is not None:
        def baseline_bound() -> str:
            pred = classify_baseline(image)
            return json.dumps(
                {"model": pred.model, "label": pred.label, "confidence": pred.confidence},
                ensure_ascii=False,
            )

        def dl_bound() -> str:
            pred = classify_dl(image)
            return json.dumps(
                {"model": pred.model, "label": pred.label, "confidence": pred.confidence},
                ensure_ascii=False,
            )

        tools.extend(
            [
                StructuredTool.from_function(
                    func=baseline_bound,
                    name="classify_baseline",
                    description="Classify the user's uploaded satellite image with the scikit-learn baseline.",
                ),
                StructuredTool.from_function(
                    func=dl_bound,
                    name="classify_dl",
                    description="Classify the user's uploaded satellite image with the PyTorch model.",
                ),
            ]
        )
    else:
        tools.extend(
            [
                StructuredTool.from_function(
                    func=baseline_classify,
                    name="classify_baseline",
                    description="Classify a satellite image given its file path (RGB, EuroSAT).",
                ),
                StructuredTool.from_function(
                    func=dl_classify,
                    name="classify_dl",
                    description="Classify a satellite image given its file path with the DL model.",
                ),
            ]
        )

    valid = ", ".join(CLASSES)

    def generate_tool(label: str, n: int = 4, seed: int = 42) -> str:
        result = generate_images(label=label, n=n, seed=seed)
        return json.dumps(
            {
                "label": result.label,
                "seed": result.seed,
                "prompt": result.prompt,
                "count": len(result.images),
            },
            ensure_ascii=False,
        )

    def rag_tool(question: str, predicted_label: str = "") -> str:
        label = predicted_label.strip() or None
        ans = ask_knowledge_base(question, predicted_label=label)
        return json.dumps(
            {
                "answer": ans.answer,
                "sources": ans.sources,
                "insufficient_evidence": ans.insufficient_evidence,
            },
            ensure_ascii=False,
        )

    tools.extend(
        [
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
    )
    return tools


def tool_catalog() -> dict[str, Any]:
    """Names and descriptions for documentation / report."""
    return {t.name: t.description for t in build_langchain_tools()}