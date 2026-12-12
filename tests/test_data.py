"""Tests of the data layer, on a tiny synthetic dataset (no download needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.classes import CLASS_TO_IDX, CLASSES
from src.data.dataset import EuroSATDataset
from src.data.splits import load_splits, make_splits, save_splits
from src.data.transforms import get_eval_transform, get_train_transform, tensor_to_pil

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
PER_CLASS = 20  # images per class in the ``fake_root`` fixture (tests/conftest.py)


def test_splits_are_disjoint_and_complete(fake_root: Path) -> None:
    splits = make_splits(fake_root, RATIOS, seed=42)
    paths = {name: {p for p, _ in samples} for name, samples in splits.items()}
    assert not paths["train"] & paths["val"]
    assert not paths["train"] & paths["test"]
    assert not paths["val"] & paths["test"]
    assert sum(len(p) for p in paths.values()) == PER_CLASS * len(CLASSES)


def test_splits_are_stratified(fake_root: Path) -> None:
    splits = make_splits(fake_root, RATIOS, seed=42)
    for name, expected in (("train", 14), ("val", 3), ("test", 3)):
        for class_name in CLASSES:
            n = sum(1 for _, label in splits[name] if label == class_name)
            assert n == expected


def test_splits_are_reproducible_and_seed_dependent(fake_root: Path) -> None:
    a = make_splits(fake_root, RATIOS, seed=42)
    b = make_splits(fake_root, RATIOS, seed=42)
    c = make_splits(fake_root, RATIOS, seed=7)
    assert a == b
    assert a != c


def test_splits_roundtrip_on_disk(fake_root: Path, tmp_path: Path) -> None:
    splits = make_splits(fake_root, RATIOS, seed=42)
    save_splits(splits, tmp_path / "out")
    assert load_splits(tmp_path / "out") == splits


def test_bad_ratios_are_rejected(fake_root: Path) -> None:
    with pytest.raises(ValueError):
        make_splits(fake_root, {"train": 0.5, "val": 0.2, "test": 0.2}, seed=42)


def test_eval_transform_shape_range_and_determinism() -> None:
    image = Image.fromarray(np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8))
    transform = get_eval_transform(64)
    out = transform(image)
    assert out.shape == (3, 64, 64)
    assert out.dtype == torch.float32
    assert out.min() >= -1.0 and out.max() <= 1.0
    assert torch.equal(out, transform(image))


def test_transform_resizes_other_sizes() -> None:
    image = Image.new("RGB", (100, 80))
    assert get_eval_transform(64)(image).shape == (3, 64, 64)


def test_tensor_to_pil_is_the_inverse_of_eval_transform() -> None:
    pixels = np.random.default_rng(2).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    restored = tensor_to_pil(get_eval_transform(64)(image))
    assert restored.mode == "RGB"
    assert np.abs(np.asarray(restored, dtype=int) - pixels.astype(int)).max() <= 1


def test_train_transform_keeps_shape_and_range() -> None:
    image = Image.new("RGB", (64, 64), (10, 200, 30))
    out = get_train_transform(64)(image)
    assert out.shape == (3, 64, 64)
    assert out.min() >= -1.0 and out.max() <= 1.0


def test_dataset_item(fake_root: Path) -> None:
    splits = make_splits(fake_root, RATIOS, seed=42)
    dataset = EuroSATDataset(fake_root, splits["val"], get_eval_transform(64))
    assert len(dataset) == len(splits["val"])
    tensor, target = dataset[0]
    assert tensor.shape == (3, 64, 64)
    assert target == CLASS_TO_IDX[splits["val"][0][1]]


def test_train_transform_is_reproducible_with_torch_seed() -> None:
    pixels = np.random.default_rng(4).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    transform = get_train_transform(64)

    def draw() -> list[torch.Tensor]:
        torch.manual_seed(123)
        return [transform(image) for _ in range(20)]

    assert all(torch.equal(a, b) for a, b in zip(draw(), draw(), strict=True))
