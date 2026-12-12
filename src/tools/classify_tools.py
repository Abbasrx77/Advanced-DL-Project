"""Classification tools (called from LangChain StructuredTools)."""

from __future__ import annotations

import logging

from PIL import Image

from src.interfaces import Prediction
from src.tools._loaders import get_baseline_classifier, get_dl_classifier
from src.tools.component_status import status_baseline, status_dl

logger = logging.getLogger(__name__)


def classify_baseline(image: Image.Image) -> Prediction:
    """Classify an image with the baseline model."""
    if image is None:
        raise ValueError("Aucune image fournie.")
    try:
        return get_baseline_classifier().predict(image.convert("RGB"))
    except Exception as exc:
        logger.exception("classify_baseline failed")
        raise RuntimeError(f"Échec de la classification baseline : {exc}") from exc


def classify_dl(image: Image.Image) -> Prediction:
    """Classify an image with the deep learning model."""
    if image is None:
        raise ValueError("Aucune image fournie.")
    try:
        return get_dl_classifier().predict(image.convert("RGB"))
    except Exception as exc:
        logger.exception("classify_dl failed")
        raise RuntimeError(f"Échec de la classification deep learning : {exc}") from exc


def _backend_tag(model: str) -> str:
    st = status_baseline() if model == "baseline" else status_dl()
    return "stub" if st.is_stub else "modèle entraîné"


def format_prediction_line(pred: Prediction) -> str:
    """One-line summary for the UI, with backend transparency."""
    tag = _backend_tag(pred.model)
    return f"**{pred.model}** ({tag}) → `{pred.label}` (confiance {pred.confidence:.1%})"


def format_predictions_comparison(items: list[tuple[Prediction, bool]]) -> str:
    """Markdown comparing baseline and DL; only compares trained models."""
    if not items:
        return "_Aucune prédiction._"
    lines = ["### Prédictions", ""]
    real_preds: list[Prediction] = []
    for pred, is_stub in items:
        source = "stub" if is_stub else "modèle entraîné"
        lines.append(
            f"**{pred.model}** ({source}) → `{pred.label}` (confiance {pred.confidence:.1%})"
        )
        if not is_stub:
            real_preds.append(pred)
    lines.append("")
    if len(real_preds) < 2:
        stub_names = [p.model for p, stub in items if stub]
        if stub_names:
            lines.append(
                "_Comparaison limitée : "
                + ", ".join(stub_names)
                + " en stub — pas de divergence inter-modèles affichée._"
            )
    elif len({p.label for p in real_preds}) == 1:
        lines.append("Les modèles entraînés disponibles sont **d'accord** sur la classe.")
    else:
        labels = ", ".join(f"{p.model}={p.label}" for p in real_preds)
        lines.append(f"**Divergence** entre modèles entraînés ({labels}).")
    return "\n".join(lines)
