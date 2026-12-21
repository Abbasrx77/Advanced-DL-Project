"""Evaluate the deep learning classifier and write metrics to ``reports/``."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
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


def resolve_default_checkpoint(config: dict[str, Any]) -> Path:
    """Resolve default checkpoint path from ``dl.checkpoint_name``."""
    dl_cfg = config.get("dl", {})
    checkpoint_name = str(dl_cfg.get("checkpoint_name", "dl_best.pt"))
    ckpt_path = Path(checkpoint_name)
    if ckpt_path.is_absolute() or ckpt_path.parts[0] == "models":
        return ckpt_path
    return Path("models") / ckpt_path


def evaluate_model(
    checkpoint: Path | None,
    config: dict[str, Any],
    split: str = "val",
    final: bool = False,
) -> dict[str, float]:
    """Compute metrics of a checkpoint on one split."""
    valid_splits = {"train", "val", "test"}
    if split not in valid_splits:
        raise ValueError(f"Unknown split '{split}'. Expected one of {sorted(valid_splits)}.")

    if split == "test" and not final:
        raise RuntimeError(
            "Evaluating on the 'test' split requires passing --final "
            "(reserved for the single final evaluation on 30/12)."
        )

    ckpt_path = Path(checkpoint) if checkpoint is not None else resolve_default_checkpoint(config)

    loaders = build_dataloaders(config)
    loader = loaders[split]
    classifier = DLClassifier(checkpoint=ckpt_path, config=config)

    y_true: list[int] = []
    y_pred: list[int] = []

    classifier.model.eval()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(classifier.device)
            logits = classifier.model(images)
            preds = torch.argmax(logits, dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(targets.tolist())

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    reports_dir = resolve_path(config, "reports")
    metrics_dir = reports_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    output_payload = {
        "split": split,
        "checkpoint": str(ckpt_path),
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
        default=None,
        help="Path to checkpoint file (defaults to models/<dl.checkpoint_name>)",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate on",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Required to evaluate on the 'test' split (final evaluation only)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    ckpt = Path(args.checkpoint) if args.checkpoint is not None else None
    metrics = evaluate_model(ckpt, config, split=args.split, final=args.final)
    print(f"Split '{args.split}' metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
