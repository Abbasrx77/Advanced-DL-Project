"""Detect user intent for free-text routing (heuristics + optional Ollama)."""

from __future__ import annotations

import re
from typing import Any, Literal

from src.config import load_config
from src.data.classes import CLASSES

ScenarioName = Literal["classification", "generation", "question"]

_CLASS_ALIASES: dict[str, str] = {
    "foret": "Forest",
    "forêt": "Forest",
    "forest": "Forest",
    "riviere": "River",
    "rivière": "River",
    "river": "River",
    "mer": "SeaLake",
    "lac": "SeaLake",
    "route": "Highway",
    "highway": "Highway",
    "autoroute": "Highway",
    "urbain": "Residential",
    "residential": "Residential",
    "industriel": "Industrial",
    "industrial": "Industrial",
    "culture": "AnnualCrop",
    "annualcrop": "AnnualCrop",
    "paturage": "Pasture",
    "pasture": "Pasture",
}


def _match_class(text: str) -> str | None:
    lower = text.lower()
    for cls in CLASSES:
        if cls.lower() in lower:
            return cls
    for alias, cls in _CLASS_ALIASES.items():
        if alias in lower:
            return cls
    return None


def _parse_generation(message: str) -> dict[str, Any] | None:
    lower = message.lower()
    if not any(
        k in lower for k in ("génère", "genere", "generate", "générer", "generer", "images")
    ):
        return None
    label = _match_class(message)
    if label is None:
        label = CLASSES[0]
    count_match = re.search(r"(\d+)\s+(?:images?|image)", lower)
    n = int(count_match.group(1)) if count_match else 4
    seed_match = re.search(r"graine\s*[=:]?\s*(\d+)", lower)
    seed = int(seed_match.group(1)) if seed_match else 42
    return {"label": label, "n": n, "seed": seed, "classify_generated": True}


def resolve_intent_heuristic(
    message: str, *, has_image: bool
) -> tuple[ScenarioName, dict[str, Any]]:
    """Keyword / pattern routing when no LLM is configured."""
    text = (message or "").strip()
    gen = _parse_generation(text) if text else None
    if gen is not None:
        return "generation", gen
    if has_image and (
        not text
        or any(k in text.lower() for k in ("class", "classe", "classifier", "prédit", "pred"))
    ):
        return "classification", {}
    if text:
        return "question", {"classify_first": has_image}
    if has_image:
        return "classification", {}
    return "question", {"classify_first": False}


def resolve_intent_llm(
    message: str, *, has_image: bool
) -> tuple[ScenarioName, dict[str, Any]] | None:
    """Optional Ollama router (``app.router_llm`` in config)."""
    config = load_config()
    router_model = (config.get("app") or {}).get("router_llm")
    if not router_model or router_model.startswith("<"):
        return None
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_ollama import ChatOllama
    except ImportError:
        return None

    classes = ", ".join(CLASSES)
    system = (
        "Tu routes les requêtes EuroSAT. Réponds UNIQUEMENT par un JSON compact :\n"
        '{"scenario":"classification"|"generation"|"question",'
        '"label":<classe ou null>,"n":<int>,"seed":<int>}\n'
        f"Classes valides : {classes}.\n"
        "generation si l'utilisateur demande des images synthétiques."
    )
    prompt = f"Image fournie : {has_image}.\nRequête : {message}"
    try:
        llm = ChatOllama(model=router_model, temperature=0)
        reply = llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
        content = str(reply.content)
        import json

        data = json.loads(content.strip().strip("`").removeprefix("json"))
        scenario: ScenarioName = data["scenario"]
        extra: dict[str, Any] = {"classify_generated": True, "classify_first": has_image}
        if scenario == "generation":
            extra.update(
                {
                    "label": data.get("label") or CLASSES[0],
                    "n": int(data.get("n", 4)),
                    "seed": int(data.get("seed", 42)),
                }
            )
        if scenario == "question":
            extra = {"classify_first": has_image}
        return scenario, extra
    except Exception:
        return None


def resolve_intent(message: str, *, has_image: bool) -> tuple[ScenarioName, dict[str, Any]]:
    """Pick scenario A/B/C for free-text entry."""
    llm_route = resolve_intent_llm(message, has_image=has_image)
    if llm_route is not None:
        return llm_route
    return resolve_intent_heuristic(message, has_image=has_image)
