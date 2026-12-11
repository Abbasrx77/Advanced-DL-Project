"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data.classes import CLASSES

PER_CLASS = 20


@pytest.fixture()
def fake_root(tmp_path: Path) -> Path:
    """A dataset with 20 random 64x64 images in each of the 10 class folders."""
    rng = np.random.default_rng(0)
    for name in CLASSES:
        (tmp_path / name).mkdir()
        for i in range(PER_CLASS):
            pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(tmp_path / name / f"{name}_{i}.jpg")
    return tmp_path
