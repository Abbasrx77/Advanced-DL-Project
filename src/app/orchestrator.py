"""Orchestrator: LangChain Runnable chains assemble each demo scenario."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from src.interfaces import GenerationResult, Prediction, RagAnswer
from src.tools.classify_tools import format_predictions_comparison
from src.tools.langchain_chains import Scenario, build_scenario_chain
from src.tools.langchain_tools import prediction_from_tool_output
from src.tools.metrics import format_metrics_markdown, load_metrics
from src.tools.rag_tool import format_rag_answer

logger = logging.getLogger(__name__)


@dataclass
class AssistantResponse:
    """Response returned to the app."""

    text: str
    tools_used: list[str] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    generation: GenerationResult | None = None
    rag_answer: RagAnswer | None = None


def _parse_prediction_entry(entry: dict[str, Any]) -> tuple[Prediction, bool] | None:
    if "error" in entry or "tool" in entry:
        return None
    return prediction_from_tool_output(entry)


class Orchestrator:
    """Routes each request through LangChain ``Runnable`` chains that call ``StructuredTool``."""

    def __init__(self) -> None:
        self._chains = {scenario: build_scenario_chain(scenario) for scenario in Scenario}

    def handle(self, scenario: Scenario | str, **inputs: Any) -> AssistantResponse:
        """Route to scenario A, B or C via the matching LangChain chain."""
        if isinstance(scenario, str):
            scenario = Scenario(scenario)
        raw = self._chains[scenario].invoke(inputs)
        if scenario == Scenario.CLASSIFICATION:
            return self._response_classification(raw)
        if scenario == Scenario.GENERATION:
            return self._response_generation(raw)
        return self._response_question(raw)

    def run_classification(self, image: Image.Image | None) -> AssistantResponse:
        return self.handle(Scenario.CLASSIFICATION, image=image)

    def run_generation_pipeline(
        self,
        label: str,
        n: int,
        seed: int,
        classify_generated: bool = True,
    ) -> AssistantResponse:
        return self.handle(
            Scenario.GENERATION,
            label=label,
            n=n,
            seed=seed,
            classify_generated=classify_generated,
        )

    def run_image_question(
        self,
        question: str,
        image: Image.Image | None,
        *,
        classify_first: bool = True,
    ) -> AssistantResponse:
        return self.handle(
            Scenario.QUESTION,
            question=question,
            image=image,
            classify_first=classify_first,
        )

    def _response_classification(self, raw: dict[str, Any]) -> AssistantResponse:
        if raw.get("error") == "missing_image":
            return AssistantResponse(
                text="Téléversez une image satellite RGB pour lancer la classification.",
            )
        items: list[tuple[Prediction, bool]] = []
        errors: list[str] = []
        for entry in raw.get("predictions", []):
            if "error" in entry:
                errors.append(f"{entry.get('tool', 'outil')} : {entry['error']}")
                continue
            parsed = _parse_prediction_entry(entry)
            if parsed:
                items.append(parsed)
        preds = [p for p, _ in items]
        sections = [format_predictions_comparison(items)]
        sections.append("")
        sections.append(format_metrics_markdown(load_metrics()))
        if errors:
            sections.append("")
            sections.append("**Avertissements**")
            sections.extend(f"- {err}" for err in errors)
        if not preds:
            sections.insert(
                0,
                "Aucun classifieur n'a répondu. Vérifiez les poids dans `models/`.",
            )
        return AssistantResponse(
            text="\n".join(sections),
            tools_used=list(raw.get("tools_used", [])),
            predictions=preds,
        )

    def _response_generation(self, raw: dict[str, Any]) -> AssistantResponse:
        gen = raw.get("generation") or {}
        generation_result: GenerationResult | None = raw.get("generation_result")
        backend = gen.get("backend", "stub")
        lines = [
            f"### Génération — `{gen.get('label', '?')}` ({backend})",
            f"- Graine : `{gen.get('seed', '')}`",
            f"- Prompt / requête : {gen.get('prompt', '')}",
            "",
        ]
        preds: list[Prediction] = []
        if raw.get("rows"):
            lines.append("### Classification des images générées")
            lines.append("")
            target = gen.get("label")
            for row in raw["rows"]:
                idx = row["index"] + 1
                parts: list[str] = []
                for name in ("classify_baseline", "classify_dl"):
                    entry = row.get(name)
                    if not entry or "error" in entry:
                        parts.append(f"{name}=erreur")
                        continue
                    pred, is_stub = prediction_from_tool_output(entry)
                    preds.append(pred)
                    src = "stub" if is_stub else "réel"
                    parts.append(f"{name}({src})→`{pred.label}`")
                mark = ""
                if target and parts:
                    ok = all(
                        prediction_from_tool_output(row[n])[0].label == target
                        for n in ("classify_baseline", "classify_dl")
                        if n in row and "error" not in row[n]
                    )
                    mark = " ✓" if ok else " ?"
                lines.append(f"- Image {idx} : {' ; '.join(parts)}{mark}")
        return AssistantResponse(
            text="\n".join(lines),
            tools_used=list(raw.get("tools_used", [])),
            predictions=preds,
            generation=generation_result,
        )

    def _response_question(self, raw: dict[str, Any]) -> AssistantResponse:
        preamble: list[str] = []
        preds: list[Prediction] = []
        for entry in raw.get("predictions", []):
            if "error" in entry:
                preamble.append(f"_Classification ignorée : {entry['error']}_")
                continue
            parsed = _parse_prediction_entry(entry)
            if parsed:
                pred, is_stub = parsed
                preds.append(pred)
                src = "stub" if is_stub else "modèle entraîné"
                preamble.append("### Contexte image (classification DL)")
                preamble.append(
                    f"Classe prédite ({src}) : **`{pred.label}`** "
                    f"(confiance {pred.confidence:.1%})."
                )
                preamble.append("")

        rag_data = raw.get("rag") or {}
        rag = RagAnswer(
            answer=rag_data.get("answer", ""),
            sources=list(rag_data.get("sources", [])),
            insufficient_evidence=bool(rag_data.get("insufficient_evidence")),
        )
        backend = rag_data.get("backend", "stub")
        text = "\n".join(
            [
                *preamble,
                format_rag_answer(rag),
                "",
                f"_Backend RAG : {backend}_",
            ]
        )
        return AssistantResponse(
            text=text,
            tools_used=list(raw.get("tools_used", [])),
            predictions=preds,
            rag_answer=rag,
        )
