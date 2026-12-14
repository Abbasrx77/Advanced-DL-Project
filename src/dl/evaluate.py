"""Evaluate the deep learning classifier and write metrics to ``reports/``."""

import argparse
import json
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import load_config, resolve_path
from src.data.classes import CLASSES
from src.data.dataset import build_dataloaders
from src.dl.predict import DLClassifier


def evaluate_model(
    checkpoint: Path, config: dict[str, Any], split: str = "val"
) -> dict[str, float]:
    """Compute metrics of a checkpoint on one split."""
    valid_splits = {"train", "val", "test"}
    if split not in valid_splits:
        raise ValueError(f"Unknown split '{split}'. Expected one of {sorted(valid_splits)}.")

    loaders = build_dataloaders(config)
    loader = loaders[split]
    classifier = DLClassifier(checkpoint=Path(checkpoint), config=config)

    y_true: list[int] = []
    y_pred: list[int] = []
    class_to_idx = {name: idx for idx, name in enumerate(CLASSES)}

    classifier.model.eval()
    import torch

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(classifier.device)
            logits = classifier.model(images)
            preds = torch.argmax(logits, dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(targets.tolist())

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    reports_dir = resolve_path(config, "reports")
    metrics_dir = reports_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    output_payload = {
        "split": split,
        "checkpoint": str(checkpoint),
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "classes": list(CLASSES),
    }
    out_file = metrics_dir / f"dl_{split}.json"
    if split == "test":
        out_file = metrics_dir / "dl.json"

    with out_file.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    return metrics


def main() -> None:
    """Command-line entry point: ``python -m src.dl.evaluate``."""
    parser = argparse.ArgumentParser(description="Evaluate DL classifier")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/dl_best.pt",
        help="Path to checkpoint file",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate on",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    metrics = evaluate_model(Path(args.checkpoint), config, split=args.split)
    print(f"Split '{args.split}' metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
