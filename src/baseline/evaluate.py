"""Evaluate the baseline classifier and write metrics to ``reports/``.

Outputs, by split:

- ``val``  : ``reports/metrics/baseline_val.json`` + ``reports/figures/baseline_val_confusion.png``
  (free to run as often as needed while developing).
- ``test`` : ``reports/metrics/baseline.json`` + ``reports/figures/baseline_confusion.png``.
  The test split may be used **once**, for the final evaluation, so ``--final`` is required.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed: we only save figures
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.baseline.train import MODEL_FILENAME, load_split_features
from src.config import load_config, resolve_path
from src.data.classes import CLASSES


def evaluate_split(model_path: Path, config: dict[str, Any], split: str) -> dict[str, Any]:
    """Full evaluation report of a saved baseline model on one split.

    Args:
        model_path: Path returned by ``train_baseline``.
        config: Project configuration.
        split: ``train``, ``val`` or ``test``.

    Returns:
        Dictionary with global metrics (macro averages), per-class metrics and the confusion
        matrix (rows = true class, columns = predicted class, in ``CLASSES`` order).
    """
    saved = joblib.load(model_path)
    x, y = load_split_features(config, split, saved["features"])
    pred = saved["pipeline"].predict(x)

    labels = list(range(len(CLASSES)))
    prec, rec, f1, support = precision_recall_fscore_support(
        y, pred, labels=labels, zero_division=0
    )
    return {
        "model": "baseline",
        "split": split,
        "seed": config["seed"],
        "n_samples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        # Macro = unweighted mean over the 10 classes: every class counts the same, even Pasture.
        "precision_macro": float(prec.mean()),
        "recall_macro": float(rec.mean()),
        "f1_macro": float(f1.mean()),
        "per_class": {
            name: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(CLASSES)
        },
        "classes": list(CLASSES),
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "model_family": saved["family"],
        "model_params": saved["params"],
        "features": saved["features"],
    }


def evaluate_baseline(
    model_path: Path, config: dict[str, Any], split: str = "val"
) -> dict[str, float]:
    """Compute metrics of a saved baseline model on one split.

    Args:
        model_path: Path returned by ``train_baseline``.
        config: Project configuration.
        split: Split to evaluate on. ``"test"`` only for the final evaluation.

    Returns:
        Metric name to value (accuracy and macro precision / recall / F1).
    """
    report = evaluate_split(model_path, config, split)
    return {k: report[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")}


def plot_confusion_matrix(report: dict[str, Any], out_path: Path) -> None:
    """Save the confusion matrix (counts, and row-normalised colours) as a PNG."""
    cm = np.array(report["confusion_matrix"])
    recall = cm / cm.sum(axis=1, keepdims=True)  # colour = share of each true class
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(recall, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(
        f"Baseline ({report['model_family']}) · {report['split']} · "
        f"accuracy {report['accuracy']:.3f} · F1 macro {report['f1_macro']:.3f}"
    )
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                fontsize=8,
                color="white" if recall[i, j] > 0.5 else "black",
            )
    fig.colorbar(im, ax=ax, label="part de la classe réelle")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Command-line entry point: ``python -m src.baseline.evaluate [--split val|test --final]``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument(
        "--final", action="store_true", help="required to evaluate on test (final evaluation only)"
    )
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("The test split is for the final evaluation only: pass --final.")

    config = load_config()
    model_path = resolve_path(config, "models") / MODEL_FILENAME
    report = evaluate_split(model_path, config, args.split)

    stem = "baseline" if args.split == "test" else "baseline_val"
    fig_name = "baseline_confusion.png" if args.split == "test" else "baseline_val_confusion.png"
    metrics_path = resolve_path(config, "reports") / "metrics" / f"{stem}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_confusion_matrix(report, resolve_path(config, "reports") / "figures" / fig_name)

    print(
        f"{args.split}: accuracy {report['accuracy']:.4f}"
        f" · precision {report['precision_macro']:.4f}"
        f" · recall {report['recall_macro']:.4f} · F1 {report['f1_macro']:.4f}"
    )
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()
