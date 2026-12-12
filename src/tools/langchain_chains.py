"""LangChain Runnable chains for scenarios A, B and C."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from langchain_core.runnables import RunnableLambda, RunnableSerializable
from PIL import Image

from src.tools.langchain_tools import build_langchain_tools, invoke_tool, tools_by_name
from src.tools.session import tool_session_scope


class Scenario(StrEnum):
    """Demo scenarios aligned with the course specification."""

    CLASSIFICATION = "classification"
    GENERATION = "generation"
    QUESTION = "question"


def _chain_classification(inputs: dict[str, Any]) -> dict[str, Any]:
    image: Image.Image | None = inputs.get("image")
    if image is None:
        return {"error": "missing_image", "tools_used": []}
    tools_used: list[str] = []
    predictions: list[dict[str, Any]] = []
    with tool_session_scope() as session:
        session.image = image.convert("RGB")
        tools = tools_by_name(build_langchain_tools(image=session.image))
        for name in ("classify_baseline", "classify_dl"):
            try:
                out = invoke_tool(tools, name)
                predictions.append(out)
                tools_used.append(name)
            except Exception as exc:  # noqa: BLE001 — surfaced in orchestrator markdown
                predictions.append({"tool": name, "error": str(exc)})
    return {"tools_used": tools_used, "predictions": predictions}


def _chain_generation_scoped(inputs: dict[str, Any]) -> dict[str, Any]:
    tools_used: list[str] = []
    rows: list[dict[str, Any]] = []
    with tool_session_scope() as session:
        tools = tools_by_name(build_langchain_tools())
        gen_out = invoke_tool(
            tools,
            "generate_images",
            {
                "label": inputs["label"],
                "n": int(inputs["n"]),
                "seed": int(inputs["seed"]),
            },
        )
        tools_used.append("generate_images")
        generation = session.last_generation
        if inputs.get("classify_generated", True) and generation is not None:
            for idx, img in enumerate(generation.images):
                row: dict[str, Any] = {"index": idx}
                img_tools = tools_by_name(build_langchain_tools(image=img))
                for name in ("classify_baseline", "classify_dl"):
                    try:
                        out = invoke_tool(img_tools, name)
                        row[name] = out
                        if name not in tools_used:
                            tools_used.append(name)
                    except Exception as exc:  # noqa: BLE001
                        row[name] = {"error": str(exc)}
                rows.append(row)
    return {
        "tools_used": tools_used,
        "generation": gen_out,
        "generation_result": generation,
        "rows": rows,
    }


def _chain_question(inputs: dict[str, Any]) -> dict[str, Any]:
    question = (inputs.get("question") or "").strip()
    image: Image.Image | None = inputs.get("image")
    classify_first = bool(inputs.get("classify_first", True))
    tools_used: list[str] = []
    predicted_label = ""
    predictions: list[dict[str, Any]] = []

    if classify_first and image is not None:
        with tool_session_scope() as session:
            session.image = image.convert("RGB")
            tools = tools_by_name(build_langchain_tools(image=session.image))
            try:
                out = invoke_tool(tools, "classify_dl")
                predictions.append(out)
                tools_used.append("classify_dl")
                predicted_label = out.get("label", "")
            except Exception as exc:  # noqa: BLE001
                predictions.append({"tool": "classify_dl", "error": str(exc)})

    tools = tools_by_name(build_langchain_tools())
    rag_out = invoke_tool(
        tools,
        "ask_knowledge_base",
        {"question": question, "predicted_label": predicted_label},
    )
    tools_used.append("ask_knowledge_base")

    return {
        "tools_used": tools_used,
        "question": question,
        "predictions": predictions,
        "rag": rag_out,
    }


def build_scenario_chain(scenario: Scenario) -> RunnableSerializable:
    """Return a LangChain Runnable that orchestrates tools for one scenario."""
    handlers = {
        Scenario.CLASSIFICATION: _chain_classification,
        Scenario.GENERATION: _chain_generation_scoped,
        Scenario.QUESTION: _chain_question,
    }
    handler = handlers.get(scenario)
    if handler is None:
        raise ValueError(f"Scénario inconnu : {scenario}")
    return RunnableLambda(handler)
