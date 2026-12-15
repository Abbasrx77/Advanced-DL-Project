"""Gradio application for the EuroSAT multimodal assistant.

Run with: ``python -m src.app.app``
"""

from __future__ import annotations

import logging

import gradio as gr

from src.app.orchestrator import Orchestrator
from src.data.classes import CLASSES
from src.tools.component_status import format_status_banner

logger = logging.getLogger(__name__)
_orchestrator = Orchestrator()


def refresh_banner() -> str:
    return format_status_banner()


def scenario_a(image: object) -> str:
    response = _orchestrator.run_classification(image)  # type: ignore[arg-type]
    logger.info("scenario A tools=%s", response.tools_used)
    return response.text


def scenario_b(
    label: str,
    n: float,
    seed: float,
    classify_generated: bool,
) -> tuple[str, list]:
    response = _orchestrator.run_generation_pipeline(
        label=label,
        n=int(n),
        seed=int(seed),
        classify_generated=classify_generated,
    )
    gallery = []
    if response.generation is not None:
        gallery = [
            (img, f"{response.generation.label} #{i + 1}")
            for i, img in enumerate(response.generation.images)
        ]
    logger.info("scenario B tools=%s", response.tools_used)
    return response.text, gallery


def scenario_c(question: str, image: object, classify_first: bool) -> str:
    response = _orchestrator.run_image_question(
        question=question,
        image=image if image is not None else None,  # type: ignore[arg-type]
        classify_first=classify_first,
    )
    logger.info("scenario C tools=%s", response.tools_used)
    return response.text


def scenario_free(message: str, image: object) -> tuple[str, list]:
    response = _orchestrator.run_free_text(
        message=message,
        image=image if image is not None else None,  # type: ignore[arg-type]
    )
    gallery = []
    if response.generation is not None:
        gallery = [
            (img, f"{response.generation.label} #{i + 1}")
            for i, img in enumerate(response.generation.images)
        ]
    logger.info("free-text scenario=%s tools=%s", response.routed_scenario, response.tools_used)
    return response.text, gallery


def build_app() -> gr.Blocks:
    """Build the Gradio interface with its three tabs."""
    with gr.Blocks(title="EuroSAT Assistant") as demo:
        gr.Markdown("# EuroSAT Assistant")
        status_md = gr.Markdown(format_status_banner())
        demo.load(refresh_banner, inputs=None, outputs=status_md)

        with gr.Tab("Assistant — texte libre"):
            gr.Markdown(
                "Décrivez votre intention en langage naturel. LangChain détecte l'intention "
                "(heuristiques, ou Ollama si `app.router_llm` est configuré) puis branche vers "
                "la chaîne A, B ou C via un `RunnableBranch`."
            )
            with gr.Row():
                f_message = gr.Textbox(
                    label="Message",
                    placeholder="Génère 3 images de forêt et classe-les",
                    lines=2,
                )
            f_image = gr.Image(type="pil", label="Image (optionnelle)", height=200)
            f_btn = gr.Button("Envoyer", variant="primary")
            f_gallery = gr.Gallery(label="Images générées", columns=4, height="auto")
            f_out = gr.Markdown()
            f_btn.click(scenario_free, inputs=[f_message, f_image], outputs=[f_out, f_gallery])

        with gr.Tab("A — Classification"):
            gr.Markdown(
                "Téléversez une image **64×64 RGB** (EuroSAT). "
                "LangChain enchaîne les outils baseline et deep learning ; "
                "les métriques de test s'affichent si elles sont dans `reports/metrics/`."
            )
            with gr.Row():
                a_image = gr.Image(type="pil", label="Image satellite", height=280)
            a_btn = gr.Button("Classer et comparer", variant="primary")
            a_out = gr.Markdown()
            a_btn.click(scenario_a, inputs=a_image, outputs=a_out)

        with gr.Tab("B — Génération puis classification"):
            gr.Markdown(
                "Génère des images conditionnelles pour une classe, puis les fait classer "
                "via les outils LangChain (scénario d'évaluation du génératif)."
            )
            with gr.Row():
                b_label = gr.Dropdown(choices=list(CLASSES), label="Classe cible", value=CLASSES[0])
                b_n = gr.Slider(1, 8, value=4, step=1, label="Nombre d'images")
                b_seed = gr.Number(value=42, precision=0, label="Graine")
            b_classify = gr.Checkbox(value=True, label="Classer les images générées")
            b_btn = gr.Button("Générer", variant="primary")
            b_gallery = gr.Gallery(label="Images générées", columns=4, height="auto")
            b_out = gr.Markdown()
            b_btn.click(
                scenario_b,
                inputs=[b_label, b_n, b_seed, b_classify],
                outputs=[b_out, b_gallery],
            )

        with gr.Tab("C — Question sur l'image"):
            gr.Markdown(
                "Posez une question sur l'occupation des sols. "
                "La chaîne LangChain peut classer l'image puis interroger le RAG ; "
                "chaque étape indique stub ou modèle entraîné."
            )
            c_image = gr.Image(type="pil", label="Image (optionnelle)", height=220)
            c_question = gr.Textbox(
                label="Question",
                placeholder="Qu'est-ce que la classe PermanentCrop sur Sentinel-2 ?",
                lines=3,
            )
            c_classify = gr.Checkbox(value=True, label="Classifier l'image pour le contexte RAG")
            c_btn = gr.Button("Obtenir une réponse sourcée", variant="primary")
            c_out = gr.Markdown()
            c_btn.click(
                scenario_c,
                inputs=[c_question, c_image, c_classify],
                outputs=c_out,
            )

        gr.Markdown(
            "---\n"
            "Orchestration : `intent_router` → `RunnableBranch` → `StructuredTool.invoke`. "
            "Voir `docs/app_orchestration.md`."
        )
    return demo


def main() -> None:
    """Launch the app locally."""
    logging.basicConfig(level=logging.INFO)
    build_app().launch()


if __name__ == "__main__":
    main()
