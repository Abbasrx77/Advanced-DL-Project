"""Image generation tool for the orchestrator."""

from __future__ import annotations

from functools import lru_cache

from src.config import load_config
from src.data.classes import CLASSES
from src.generative.generate import ConditionalGenerator, default_checkpoint
from src.interfaces import GenerationResult


@lru_cache(maxsize=1)
def _load_generator() -> ConditionalGenerator:
    """Load the generator once and keep it in memory for the following calls."""
    config = load_config()
    path = default_checkpoint(config)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m src.generative.train`.")
    return ConditionalGenerator(path, config)


def generate_images(label: str, n: int, seed: int) -> GenerationResult:
    """Generate synthetic images of a EuroSAT class.

    Args:
        label: EuroSAT class name, or a free-text request that names one
            (e.g. ``"une zone industrielle"``).
        n: Number of images.
        seed: Random seed.

    Returns:
        Generation result.
    """
    generator = _load_generator()
    if label in CLASSES:
        return generator.generate(label, n, seed)
    return generator.generate_from_text(label, n, seed)  # ValueError if no class is found
