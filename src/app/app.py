"""Gradio application for the EuroSAT multimodal assistant.

Run with: ``python -m src.app.app``

Environment:
    EUROSAT_USE_STUBS=1   force stub models (default: auto — stubs if weights missing).
"""

from __future__ import annotations

import logging

import gradio as gr

from src.app.orchestrator import Orchestrator
from src.data.classes import CLASSES
from src.tools._loaders import use_stubs

logger = logging.getLogger(__name__)
_orchestrator = Orchestrator()


def _status_banner() -> str:
    mode = "**stubs (démo)**" if use_stubs() else "**composants réels** (poids détectés ou forcés)"
    return (
        f"Mode : {mode}. "
        "Les trois scénarios A (classification), B (génération → classification) et "
        "C (question + RAG) sont branchés sur l'orchestrateur LangChain."
    )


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
        gallery = [(img, f"{response.generation.label} #{i + 1}") for i, img in enumerate(response.generation.images)]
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


def build_app() -> gr.Blocks:
    """Build the Gradio interface with its three tabs."""
    with gr.Blocks(title="EuroSAT Assistant") as demo:
        gr.Markdown("# EuroSAT Assistant")
        gr.Markdown(_status_banner())

        with gr.Tab("A — Classification"):
            gr.Markdown(
                "Téléversez une image **64×64 RGB** (EuroSAT). "
                "Les modèles baseline et deep learning sont appelés en parallèle ; "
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
                "par la baseline et le modèle DL (scénario d'évaluation du génératif)."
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
                "Si une image est fournie, le classifieur DL fournit une classe optionnelle au RAG ; "
                "les réponses citent les sources ou signalent un manque de preuves."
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
            "**Orchestration** : `src/app/orchestrator.py` route chaque scénario vers les outils "
            "`src/tools/` (wrappers LangChain dans `langchain_tools.py`). "
            "Remplacez les stubs en déposant les poids dans `models/` et en fusionnant les composants."
        )
    return demo


def main() -> None:
    """Launch the app locally."""
    logging.basicConfig(level=logging.INFO)
    build_app().launch()


if __name__ == "__main__":
    main()