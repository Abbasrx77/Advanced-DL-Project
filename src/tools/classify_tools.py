"""Classification tools for the orchestrator."""

from __future__ import annotations

import logging

from PIL import Image

from src.interfaces import Prediction
from src.tools._loaders import get_baseline_classifier, get_dl_classifier

logger = logging.getLogger(__name__)


def classify_baseline(image: Image.Image) -> Prediction:
    """Classify an image with the baseline model.

    Args:
        image: PIL RGB image.

    Returns:
        Baseline prediction.
    """
    if image is None:
        raise ValueError("Aucune image fournie.")
    try:
        return get_baseline_classifier().predict(image.convert("RGB"))
    except Exception as exc:
        logger.exception("classify_baseline failed")
        raise RuntimeError(f"Échec de la classification baseline : {exc}") from exc


def classify_dl(image: Image.Image) -> Prediction:
    """Classify an image with the deep learning model.

    Args:
        image: PIL RGB image.

    Returns:
        Deep learning prediction.
    """
    if image is None:
        raise ValueError("Aucune image fournie.")
    try:
        return get_dl_classifier().predict(image.convert("RGB"))
    except Exception as exc:
        logger.exception("classify_dl failed")
        raise RuntimeError(f"Échec de la classification deep learning : {exc}") from exc


def format_prediction(pred: Prediction) -> str:
    """One-line summary for the UI."""
    return f"**{pred.model}** → `{pred.label}` (confiance {pred.confidence:.1%})"


def format_predictions_comparison(preds: list[Prediction]) -> str:
    """Markdown comparing baseline and DL predictions."""
    if not preds:
        return "_Aucune prédiction._"
    lines = ["### Prédictions", ""]
    for p in preds:
        lines.append(format_prediction(p))
    agree = len({p.label for p in preds}) == 1
    lines.append("")
    if len(preds) >= 2:
        if agree:
            lines.append("Les deux modèles sont **d'accord** sur la classe.")
        else:
            labels = ", ".join(f"{p.model}={p.label}" for p in preds)
            lines.append(f"**Divergence** entre modèles ({labels}).")
    return "\n".join(lines)