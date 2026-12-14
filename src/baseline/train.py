"""Train the baseline classifier on the train split (validation split for model selection).

Protocol (the test split is never touched here):
1. extract the hand-crafted features of the train and validation images;
2. for each model family and each hyper-parameter combination of the grids in the config,
   fit on **train** and score on **validation**;
3. keep the best combination (criterion: ``baseline.selection_metric`` on validation);
4. refit it on train, with class probabilities enabled, and save it to ``models/``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.baseline.features import extract_features_batch, feature_config
from src.config import load_config, resolve_path
from src.data.classes import CLASS_TO_IDX
from src.data.download import find_dataset_root
from src.data.splits import load_splits
from src.data.transforms import load_rgb

MODEL_FILENAME = "baseline.joblib"


def load_split_features(
    config: dict[str, Any], split: str, features_cfg: dict[str, Any] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the feature matrix and the integer labels of one split.

    Args:
        config: Project configuration.
        split: ``train``, ``val`` or ``test``.
        features_cfg: Feature configuration; defaults to the one of ``config``.

    Returns:
        ``(X, y)``: features of shape ``(n_images, n_features)`` and integer labels ``(n_images,)``.
    """
    data_root = find_dataset_root(resolve_path(config, "data"))
    if data_root is None:
        raise FileNotFoundError("Dataset not found: run `python -m src.data.download` first.")
    samples = load_splits(resolve_path(config, "splits"))[split]
    images: list[Image.Image] = [load_rgb(str(data_root / path)) for path, _ in samples]
    cfg = features_cfg or feature_config(config)
    x = extract_features_batch(images, cfg)
    y = np.array([CLASS_TO_IDX[label] for _, label in samples])
    return x, y


def build_model(family: str, params: dict[str, Any], seed: int, probability: bool) -> Pipeline:
    """Create an (unfitted) scikit-learn pipeline for one model family.

    Features are standardised first: SVM and logistic regression need features on comparable
    scales (a HOG value and a histogram bin differ by orders of magnitude). Random forests do
    not need it, but the common pipeline keeps the code simple and does no harm.

    Args:
        family: ``svm``, ``random_forest`` or ``logreg``.
        params: Hyper-parameters of the classifier.
        seed: Random seed.
        probability: For the SVM, add the probability calibration (slower to fit).
    """
    if family == "svm":
        clf = SVC(kernel="rbf", random_state=seed, **params)
        if probability:
            # An SVM outputs distances, not probabilities. Platt scaling (a sigmoid fitted with
            # 5-fold cross-validation) turns them into probabilities. This is what
            # SVC(probability=True) did internally; the explicit wrapper is the supported way.
            clf = CalibratedClassifierCV(clf, method="sigmoid", cv=5, ensemble=False)
    elif family == "random_forest":
        clf = RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    elif family == "logreg":
        clf = LogisticRegression(max_iter=2000, random_state=seed, **params)
    else:
        raise ValueError(f"Unknown model family {family!r}")
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def _grid(search: dict[str, list]) -> list[dict[str, Any]]:
    """All combinations of a ``{param: [values]}`` grid."""
    keys = list(search)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*search.values())]


def _fit_and_score(
    family: str, params: dict[str, Any], seed: int, data: tuple[np.ndarray, ...]
) -> dict[str, Any]:
    """Fit one candidate on train, score it on validation."""
    x_tr, y_tr, x_val, y_val = data
    start = time.perf_counter()
    model = build_model(family, params, seed, probability=False).fit(x_tr, y_tr)
    pred = model.predict(x_val)
    return {
        "family": family,
        "params": json.dumps(params),
        "val_accuracy": accuracy_score(y_val, pred),
        "val_f1_macro": f1_score(y_val, pred, average="macro"),
        "fit_seconds": time.perf_counter() - start,
    }


def search_hyperparameters(
    config: dict[str, Any], x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray, y_val: np.ndarray
) -> pd.DataFrame:
    """Score every candidate of the config grids on the validation split.

    Returns:
        One row per candidate, sorted from best to worst validation score.
    """
    seed = config["seed"]
    candidates = [
        (family, params)
        for family, grid in config["baseline"]["search"].items()
        for params in _grid(grid)
    ]
    print(f"{len(candidates)} candidates to evaluate on the validation split")
    # SVM / logreg use one core each, so we run candidates side by side. The random forest
    # already parallelises its trees, which only oversubscribes slightly: acceptable.
    rows = Parallel(n_jobs=config["baseline"].get("n_jobs", 1), verbose=5)(
        delayed(_fit_and_score)(f, p, seed, (x_tr, y_tr, x_val, y_val)) for f, p in candidates
    )
    metric = "val_" + config["baseline"]["selection_metric"]
    return pd.DataFrame(rows).sort_values(metric, ascending=False).reset_index(drop=True)


def train_baseline(config: dict[str, Any]) -> Path:
    """Extract features, tune on validation, refit the best model and save it.

    Args:
        config: Project configuration.

    Returns:
        Path to the saved model.
    """
    fcfg = feature_config(config)
    print("Extracting train features ...")
    x_tr, y_tr = load_split_features(config, "train", fcfg)
    print("Extracting validation features ...")
    x_val, y_val = load_split_features(config, "val", fcfg)
    print(f"train {x_tr.shape}, val {x_val.shape}")

    results = search_hyperparameters(config, x_tr, y_tr, x_val, y_val)
    best = results.iloc[0]
    family, params = best["family"], json.loads(best["params"])
    print(results.to_string())
    print(f"\nBest on validation: {family} {params} (macro-F1 {best['val_f1_macro']:.4f})")

    # Refit the winner on train, this time with probabilities (needed for Prediction.probs).
    model = build_model(family, params, config["seed"], probability=True).fit(x_tr, y_tr)

    models_dir = resolve_path(config, "models")
    metrics_dir = resolve_path(config, "reports") / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / MODEL_FILENAME
    joblib.dump(
        {
            "pipeline": model,
            "features": fcfg,
            "family": family,
            "params": params,
            "seed": config["seed"],
        },
        model_path,
    )
    results.to_csv(metrics_dir / "baseline_tuning.csv", index=False)
    print(f"Saved {model_path}")
    return model_path


def feature_ablation(config: dict[str, Any]) -> pd.DataFrame:
    """Score each feature group (and combination) on validation with a fixed default SVM.

    Answers "what does each block of descriptors bring?" for the report. The SVM uses the
    middle value of each grid in the config, so no search is done here.
    """
    grid = config["baseline"]["search"]["svm"]
    params = {k: v[len(v) // 2] for k, v in grid.items()}
    rows = []
    for groups in (
        ["color"],
        ["texture"],
        ["hog"],
        ["color", "texture"],
        ["color", "texture", "hog"],
    ):
        fcfg = {**feature_config(config), "groups": groups}
        x_tr, y_tr = load_split_features(config, "train", fcfg)
        x_val, y_val = load_split_features(config, "val", fcfg)
        row = _fit_and_score("svm", params, config["seed"], (x_tr, y_tr, x_val, y_val))
        rows.append(
            {
                "groups": "+".join(groups),
                "n_features": x_tr.shape[1],
                "val_accuracy": row["val_accuracy"],
                "val_f1_macro": row["val_f1_macro"],
            }
        )
        print(rows[-1])
    table = pd.DataFrame(rows)
    out = resolve_path(config, "reports") / "metrics" / "baseline_ablation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    return table


def main() -> None:
    """Command-line entry point: ``python -m src.baseline.train [--ablation]``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ablation", action="store_true", help="feature-group ablation on val")
    args = parser.parse_args()
    config = load_config()
    if args.ablation:
        print(feature_ablation(config).to_string(index=False))
    else:
        train_baseline(config)


if __name__ == "__main__":
    main()
