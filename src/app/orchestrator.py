"""Orchestrator: routes a user request to the right tool(s) and assembles the response."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from PIL import Image

from src.interfaces import GenerationResult, Prediction, RagAnswer
from src.tools.classify_tools import (
    classify_baseline,
    classify_dl,
    format_predictions_comparison,
)
from src.tools.generate_tool import generate_images
from src.tools.metrics import format_metrics_markdown, load_metrics
from src.tools.rag_tool import ask_knowledge_base, format_rag_answer

logger = logging.getLogger(__name__)


@dataclass
class AssistantResponse:
    """Response returned to the app.

    Attributes:
        text: Message shown to the user.
        tools_used: Names of the tools called, in order.
        predictions: Classifier outputs, if any.
        generation: Generation output, if any.
        rag_answer: RAG output, if any.
    """

    text: str
    tools_used: list[str] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    generation: GenerationResult | None = None
    rag_answer: RagAnswer | None = None


class Orchestrator:
    """Entry point used by the app for every user request.

    Routing (explicit UI scenarios, no free-form LLM router required):

    - **Scenario A** — ``run_classification``: baseline + DL, comparison + test metrics.
    - **Scenario B** — ``run_generation_pipeline``: generate then classify each image.
    - **Scenario C** — ``run_image_question``: optional classify on image, then RAG with label context.
    """

    def run_classification(self, image: Image.Image | None) -> AssistantResponse:
        tools_used: list[str] = []
        preds: list[Prediction] = []
        errors: list[str] = []
        if image is None:
            return AssistantResponse(
                text="Téléversez une image satellite RGB pour lancer la classification.",
                tools_used=tools_used,
            )
        for name, fn in (("classify_baseline", classify_baseline), ("classify_dl", classify_dl)):
            try:
                preds.append(fn(image))
                tools_used.append(name)
            except RuntimeError as exc:
                errors.append(str(exc))
                logger.warning("%s: %s", name, exc)
        sections = [format_predictions_comparison(preds)]
        sections.append("")
        sections.append(format_metrics_markdown(load_metrics()))
        if errors:
            sections.append("")
            sections.append("**Avertissements**")
            for err in errors:
                sections.append(f"- {err}")
        if not preds:
            sections.insert(0, "Aucun classifieur n'a répondu. Vérifiez les poids dans `models/`.")
        return AssistantResponse(
            text="\n".join(sections),
            tools_used=tools_used,
            predictions=preds,
        )

    def run_generation_pipeline(
        self,
        label: str,
        n: int,
        seed: int,
        classify_generated: bool = True,
    ) -> AssistantResponse:
        tools_used: list[str] = []
        try:
            generation = generate_images(label=label, n=n, seed=seed)
            tools_used.append("generate_images")
        except (ValueError, RuntimeError) as exc:
            return AssistantResponse(text=str(exc), tools_used=tools_used)

        lines = [
            f"### Génération — `{generation.label}`",
            f"- Graine : `{generation.seed}`",
            f"- Prompt / requête : {generation.prompt}",
            "",
        ]
        preds: list[Prediction] = []
        if classify_generated:
            lines.append("### Classification des images générées")
            lines.append("")
            for i, img in enumerate(generation.images):
                row_preds: list[Prediction] = []
                for name, fn in (("classify_baseline", classify_baseline), ("classify_dl", classify_dl)):
                    try:
                        row_preds.append(fn(img))
                        if name not in tools_used:
                            tools_used.append(name)
                    except RuntimeError as exc:
                        lines.append(f"- Image {i + 1} ({name}) : erreur — {exc}")
                if row_preds:
                    preds.extend(row_preds)
                    parts = " ; ".join(f"{p.model}→`{p.label}`" for p in row_preds)
                    target_ok = all(p.label == generation.label for p in row_preds)
                    mark = "✓" if target_ok else "?"
                    lines.append(f"- Image {i + 1} : {parts} {mark}")
        return AssistantResponse(
            text="\n".join(lines),
            tools_used=tools_used,
            predictions=preds,
            generation=generation,
        )

    def run_image_question(
        self,
        question: str,
        image: Image.Image | None,
        *,
        classify_first: bool = True,
    ) -> AssistantResponse:
        tools_used: list[str] = []
        predicted_label: str | None = None
        preds: list[Prediction] = []
        preamble: list[str] = []

        if classify_first and image is not None:
            preamble.append("### Contexte image (classification DL)")
            try:
                pred = classify_dl(image)
                preds.append(pred)
                tools_used.append("classify_dl")
                predicted_label = pred.label
                preamble.append(
                    f"Classe prédite pour contextualiser la question : **`{pred.label}`** "
                    f"(confiance {pred.confidence:.1%})."
                )
            except RuntimeError as exc:
                preamble.append(f"_Classification ignorée : {exc}_")
            preamble.append("")

        tools_used.append("ask_knowledge_base")
        rag = ask_knowledge_base(question, predicted_label=predicted_label)
        text = "\n".join([*preamble, format_rag_answer(rag)])
        return AssistantResponse(
            text=text,
            tools_used=tools_used,
            predictions=preds,
            rag_answer=rag,
        )

    def handle(self, message: str, image: Image.Image | None = None) -> AssistantResponse:
        """Legacy hook: route simple text + optional image to scenario C."""
        return self.run_image_question(message, image, classify_first=image is not None)