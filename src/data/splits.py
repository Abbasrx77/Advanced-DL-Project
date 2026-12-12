"""Create, save and load the frozen train/val/test splits.

Splits are computed once, saved in ``splits/`` and committed. The test split is used only
for the final evaluation.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.config import load_config, resolve_path
from src.data.classes import CLASSES
from src.data.download import find_dataset_root

SPLIT_NAMES = ("train", "val", "test")


def make_splits(
    data_root: Path, ratios: dict[str, float], seed: int
) -> dict[str, list[tuple[str, str]]]:
    """Split the dataset into train/val/test, stratified by class.

    Each class is split on its own with the same ratios, so every split keeps the class
    proportions of the full dataset. The result only depends on the file names and the seed.

    Args:
        data_root: Dataset root (one sub-directory per class).
        ratios: Fraction per split name (``train``, ``val``, ``test``), from the config.
        seed: Random seed, from the config.

    Returns:
        For each split name, a list of ``(relative_image_path, class_name)`` pairs.
    """
    if set(ratios) != set(SPLIT_NAMES):
        raise ValueError(f"ratios must have exactly the keys {SPLIT_NAMES}, got {set(ratios)}")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"ratios must sum to 1, got {sum(ratios.values())}")

    data_root = Path(data_root)
    rng = np.random.default_rng(seed)
    splits: dict[str, list[tuple[str, str]]] = {name: [] for name in SPLIT_NAMES}

    for class_name in CLASSES:
        # sorted() makes the file order independent of the file system
        files = sorted((data_root / class_name).glob("*.jpg"))
        paths = [f"{class_name}/{f.name}" for f in files]
        order = rng.permutation(len(paths))

        n_train = round(ratios["train"] * len(paths))
        n_val = round(ratios["val"] * len(paths))
        bounds = {
            "train": order[:n_train],
            "val": order[n_train : n_train + n_val],
            "test": order[n_train + n_val :],  # the rest, so nothing is lost by rounding
        }
        for name, idx in bounds.items():
            splits[name].extend((paths[i], class_name) for i in idx)

    for name in SPLIT_NAMES:
        splits[name].sort()  # stable order, clean diffs when the CSV is committed
    return splits


def save_splits(splits: dict[str, list[tuple[str, str]]], out_dir: Path) -> None:
    """Write the splits to ``out_dir`` (one CSV file per split, columns ``path,label``).

    Args:
        splits: Output of :func:`make_splits`.
        out_dir: Destination directory (normally ``paths.splits``).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, samples in splits.items():
        with (out_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["path", "label"])
            writer.writerows(samples)


def load_splits(split_dir: Path) -> dict[str, list[tuple[str, str]]]:
    """Read the splits saved by :func:`save_splits`.

    Args:
        split_dir: Directory containing the split files.

    Returns:
        Same structure as :func:`make_splits`.
    """
    split_dir = Path(split_dir)
    splits: dict[str, list[tuple[str, str]]] = {}
    for name in SPLIT_NAMES:
        with (split_dir / f"{name}.csv").open(newline="", encoding="utf-8") as f:
            splits[name] = [(row["path"], row["label"]) for row in csv.DictReader(f)]
    return splits


def main() -> None:
    """Command-line entry point: ``python -m src.data.splits`` (writes ``splits/*.csv``)."""
    config = load_config()
    data_root = find_dataset_root(resolve_path(config, "data"))
    if data_root is None:
        raise SystemExit("Dataset not found: run `python -m src.data.download` first.")
    ratios = {name: config["split"][name] for name in SPLIT_NAMES}
    splits = make_splits(data_root, ratios, config["seed"])
    save_splits(splits, resolve_path(config, "splits"))
    for name, samples in splits.items():
        print(f"{name:5s} {len(samples):6d} images")


if __name__ == "__main__":
    main()
