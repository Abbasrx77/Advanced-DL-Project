"""PyTorch datasets and data loaders built from the frozen splits."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config import resolve_path
from src.data.classes import CLASS_TO_IDX
from src.data.download import find_dataset_root
from src.data.splits import SPLIT_NAMES, load_splits
from src.data.transforms import get_eval_transform, get_train_transform, load_rgb


class EuroSATDataset(Dataset):
    """Dataset over one split, compatible with ``torch.utils.data.DataLoader``.

    Args:
        data_root: Dataset root (one sub-directory per class).
        samples: ``(relative_image_path, class_name)`` pairs for this split.
        transform: Transform from ``src/data/transforms.py``.
    """

    def __init__(
        self,
        data_root: Path,
        samples: list[tuple[str, str]],
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Return ``(image_tensor, class_index)`` for sample ``index``."""
        rel_path, class_name = self.samples[index]
        image = load_rgb(str(self.data_root / rel_path))
        if self.transform is not None:
            image = self.transform(image)
        return image, CLASS_TO_IDX[class_name]


def build_dataloaders(config: dict[str, Any]) -> dict[str, DataLoader]:
    """Build one data loader per split from the config.

    ``train`` uses the augmenting transform and is shuffled; ``val`` and ``test`` use the
    deterministic evaluation transform and keep a fixed order.

    Args:
        config: Project configuration.

    Returns:
        Data loader per split name (``train``, ``val``, ``test``).
    """
    data_root = find_dataset_root(resolve_path(config, "data"))
    if data_root is None:
        raise FileNotFoundError("Dataset not found: run `python -m src.data.download` first.")
    splits = load_splits(resolve_path(config, "splits"))

    size = config["image_size"]
    batch_size = config["data"]["batch_size"]
    num_workers = config["data"]["num_workers"]

    loaders: dict[str, DataLoader] = {}
    for name in SPLIT_NAMES:
        is_train = name == "train"
        transform = get_train_transform(size) if is_train else get_eval_transform(size)
        dataset = EuroSATDataset(data_root, splits[name], transform)
        # A seeded generator makes the shuffling order reproducible from run to run.
        generator = torch.Generator().manual_seed(config["seed"]) if is_train else None
        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            generator=generator,
        )
    return loaders
