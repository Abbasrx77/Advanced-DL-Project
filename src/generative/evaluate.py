"""Evaluate generated images with the project classifiers and write metrics to ``reports/``.

``python -m src.generative.evaluate [--n-per-class 200] [--seed 0]``

Protocol: for each of the 10 classes, generate ``n`` images conditioned on that class, give them
to each available classifier (baseline SVM ``models/baseline.joblib``, ResNet18
``models/dl_best.pt``) and measure the share classified in the requested class
("class-consistency accuracy"). The same protocol is applied to ``n`` **real** validation images
per class, which gives the ceiling each classifier can reach: a generator cannot be judged
"bad" by a classifier for errors the classifier also makes on real images.

Only the validation split is used: the test split stays reserved for the classifiers' final
evaluation.

Outputs:

- ``reports/metrics/generative_eval.json``: per classifier, global and per-class accuracy,
  mean confidence and confusion matrix, for generated and real images.
- ``reports/figures/generative_samples.png``: a grid of generated images, one row per class.
- ``reports/figures/generative_confusion_<classifier>.png``: confusion matrices.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no display needed: we only save figures
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.config import load_config, resolve_path
from src.data.classes import CLASS_TO_IDX, CLASSES, NUM_CLASSES
from src.data.download import find_dataset_root
from src.data.splits import load_splits
from src.data.transforms import load_rgb
from src.generative.generate import ConditionalGenerator, default_checkpoint
from src.interfaces import Classifier, Generator

EVAL_DEFAULTS: dict[str, Any] = {"n_per_class": 200, "seed": 0}


def score_images(
    classifier: Classifier, images_by_class: dict[str, list[Image.Image]], desc: str = ""
) -> dict[str, Any]:
    """Classify images whose intended class is known and summarise the agreement.

    Args:
        classifier: Any ``interfaces.Classifier``.
        images_by_class: Intended class name -> PIL images.
        desc: Progress bar label.

    Returns:
        ``accuracy`` (share predicted as the intended class), ``per_class`` accuracy,
        ``mean_confidence`` (probability given to the intended class) and
        ``confusion_matrix`` (rows = intended class, columns = predicted class).
    """
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    confidences: list[float] = []
    total = sum(len(v) for v in images_by_class.values())
    with tqdm(total=total, desc=desc) as bar:
        for label, images in images_by_class.items():
            for image in images:
                pred = classifier.predict(image)
                confusion[CLASS_TO_IDX[label], CLASS_TO_IDX[pred.label]] += 1
                confidences.append(pred.probs[label])
                bar.update()
    counts = confusion.sum(axis=1)
    per_class = {
        name: float(confusion[i, i] / counts[i])
        for i, name in enumerate(CLASSES)
        if counts[i] > 0
    }
    return {
        "n_images": int(confusion.sum()),
        "accuracy": float(np.trace(confusion) / confusion.sum()),
        "per_class": per_class,
        "mean_confidence": float(np.mean(confidences)),
        "confusion_matrix": confusion.tolist(),
    }


def generate_by_class(generator: Generator, n: int, seed: int) -> dict[str, list[Image.Image]]:
    """Generate ``n`` images per class (seed ``seed + class index``, so classes differ)."""
    return {
        name: generator.generate(name, n, seed + i).images for i, name in enumerate(CLASSES)
    }


def evaluate_generator(
    generator: Generator, classifier: Classifier, config: dict[str, Any]
) -> dict[str, float]:
    """Compute quality metrics of the generator.

    Args:
        generator: Trained generator.
        classifier: Trained classifier, used to check that generated images match their label.
        config: Project configuration (``generative.eval.n_per_class`` and ``seed``).

    Returns:
        Metric name to value: ``accuracy`` (share of generated images classified in the
        requested class), ``mean_confidence`` and ``accuracy_<class>`` for each class.
    """
    params = eval_params(config)
    images = generate_by_class(generator, params["n_per_class"], params["seed"])
    result = score_images(classifier, images)
    metrics = {"accuracy": result["accuracy"], "mean_confidence": result["mean_confidence"]}
    metrics.update({f"accuracy_{k}": v for k, v in result["per_class"].items()})
    return metrics


def eval_params(config: dict[str, Any]) -> dict[str, Any]:
    """Evaluation parameters: defaults overridden by ``generative.eval`` in the config."""
    section = (config.get("generative") or {}).get("eval") or {}
    return {key: section.get(key, value) for key, value in EVAL_DEFAULTS.items()}


def real_val_images(config: dict[str, Any], n: int, seed: int) -> dict[str, list[Image.Image]]:
    """``n`` real validation images per class, drawn at random with a fixed seed."""
    data_root = find_dataset_root(resolve_path(config, "data"))
    if data_root is None:
        raise FileNotFoundError("Dataset not found: run `python -m src.data.download` first.")
    by_class: dict[str, list[str]] = {name: [] for name in CLASSES}
    for rel_path, name in load_splits(resolve_path(config, "splits"))["val"]:
        by_class[name].append(rel_path)
    rng = random.Random(seed)
    return {
        name: [load_rgb(str(data_root / p)) for p in rng.sample(paths, min(n, len(paths)))]
        for name, paths in by_class.items()
    }


def load_classifiers(config: dict[str, Any]) -> dict[str, Classifier]:
    """Load every classifier whose weights are present in ``models/``.

    The deep learning classifier lives on another branch until it is merged: if its module or
    weights are missing it is skipped with a message instead of failing.
    """
    models_dir = resolve_path(config, "models")
    classifiers: dict[str, Classifier] = {}
    baseline_path = models_dir / "baseline.joblib"
    if baseline_path.exists():
        from src.baseline.predict import BaselineClassifier

        classifiers["baseline"] = BaselineClassifier(baseline_path, config)
    else:
        print(f"Skipping baseline: {baseline_path} not found (python -m src.baseline.train)")
    dl_name = (config.get("dl") or {}).get("checkpoint_name", "dl_best.pt")
    dl_path = models_dir / dl_name
    try:
        from src.dl.predict import DLClassifier
    except ImportError as err:
        print(f"Skipping dl: src.dl.predict not available ({err})")
    else:
        if dl_path.exists():
            classifiers["dl"] = DLClassifier(dl_path, config)
        else:
            print(f"Skipping dl: {dl_path} not found")
    return classifiers


def save_samples_figure(generator: Generator, path: Path, per_row: int = 8, seed: int = 0) -> None:
    """Grid of generated images, one row per class with its name."""
    fig, axes = plt.subplots(NUM_CLASSES, per_row, figsize=(per_row * 1.1, NUM_CLASSES * 1.15))
    for i, name in enumerate(CLASSES):
        for j, image in enumerate(generator.generate(name, per_row, seed + i).images):
            ax = axes[i, j]
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle("Images générées par le cGAN (une ligne par classe demandée)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_confusion_figure(confusion: list[list[int]], title: str, path: Path) -> None:
    """Row-normalised confusion matrix (rows = requested class, columns = predicted class)."""
    matrix = np.array(confusion, dtype=float)
    matrix = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES), CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(NUM_CLASSES), CLASSES, fontsize=8)
    ax.set_xlabel("Classe prédite par le classifieur")
    ax.set_ylabel("Classe demandée au générateur")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if matrix[i, j] >= 0.01:
                color = "white" if matrix[i, j] > 0.5 else "black"
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color=color)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    """Command-line entry point: ``python -m src.generative.evaluate``."""
    parser = argparse.ArgumentParser(description="Evaluate the generator with the classifiers.")
    parser.add_argument("--checkpoint", default=None, help="default: models/generator.pt")
    parser.add_argument("--n-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config()
    params = eval_params(config)
    n = args.n_per_class or params["n_per_class"]
    seed = params["seed"] if args.seed is None else args.seed
    checkpoint = Path(args.checkpoint) if args.checkpoint else default_checkpoint(config)

    generator = ConditionalGenerator(checkpoint, config)
    classifiers = load_classifiers(config)
    if not classifiers:
        raise SystemExit("No classifier available: train the baseline or download dl_best.pt.")

    figures = resolve_path(config, "reports") / "figures"
    save_samples_figure(generator, figures / "generative_samples.png", seed=seed)

    generated = generate_by_class(generator, n, seed)
    real = real_val_images(config, n, config["seed"])
    report: dict[str, Any] = {
        "checkpoint": checkpoint.name,
        "n_per_class": n,
        "seed": seed,
        "classes": list(CLASSES),
        "classifiers": {},
    }
    for name, classifier in classifiers.items():
        gen_scores = score_images(classifier, generated, desc=f"{name} / generated")
        real_scores = score_images(classifier, real, desc=f"{name} / real val")
        report["classifiers"][name] = {"generated": gen_scores, "real_val": real_scores}
        save_confusion_figure(
            gen_scores["confusion_matrix"],
            f"{name} sur images générées : {gen_scores['accuracy']:.1%} dans la bonne classe",
            figures / f"generative_confusion_{name}.png",
        )
        print(
            f"{name}: generated {gen_scores['accuracy']:.1%} in the requested class "
            f"(real val images: {real_scores['accuracy']:.1%})"
        )

    out = resolve_path(config, "reports") / "metrics" / "generative_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Metrics written to {out}")


if __name__ == "__main__":
    main()
