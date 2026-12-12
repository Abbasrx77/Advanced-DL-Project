"""Image generation tool for the orchestrator."""

from __future__ import annotations

import logging

from src.interfaces import GenerationResult
from src.tools._loaders import get_generator

logger = logging.getLogger(__name__)


def generate_images(label: str, n: int = 4, seed: int = 42) -> GenerationResult:
    """Generate synthetic images of a EuroSAT class.

    Args:
        label: EuroSAT class name.
        n: Number of images.
        seed: Random seed.

    Returns:
        Generation result.
    """
    if not label:
        raise ValueError("Classe non renseignée.")
    n = max(1, min(int(n), 16))
    try:
        return get_generator().generate(label=label, n=n, seed=int(seed))
    except ValueError:
        raise
    except Exception as exc:
        logger.exception("generate_images failed")
        raise RuntimeError(f"Échec de la génération : {exc}") from exc
