"""Tests of the baseline: features, training, inference and evaluation (tiny synthetic data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.baseline.evaluate import evaluate_baseline
from src.baseline.features import extract_features, extract_features_batch, feature_config
from src.baseline.predict import BaselineClassifier
from src.baseline.train import train_baseline
from src.config import load_config
from src.data.classes import CLASSES
from src.data.splits import make_splits, save_splits
from src.interfaces import Classifier, Prediction


@pytest.fixture()
def image() -> Image.Image:
    pixels = np.random.default_rng(3).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def test_feature_length_per_group(image: Image.Image) -> None:
    cfg = feature_config(load_config())
    # color: 3 x 16 histogram bins + 12 statistics ; texture: 10 LBP bins + 3 ; hog: 4x4 cells
    # grouped in 3x3 blocks of 2x2 cells x 9 orientations
    expected = {"color": 60, "texture": 13, "hog": 324}
    for group, size in expected.items():
        assert extract_features(image, {**cfg, "groups": [group]}).shape == (size,)
    assert extract_features(image, cfg).shape == (sum(expected.values()),)


def test_features_are_deterministic_and_size_independent(image: Image.Image) -> None:
    cfg = feature_config(load_config())
    assert np.array_equal(extract_features(image, cfg), extract_features(image, cfg))
    big = image.resize((128, 100))  # an uploaded image of another size is resized to 64x64
    assert extract_features(big, cfg).shape == extract_features(image, cfg).shape


def test_unknown_feature_group_is_rejected(image: Image.Image) -> None:
    with pytest.raises(ValueError):
        extract_features(image, {**feature_config(load_config()), "groups": ["nope"]})


def test_batch_matches_single(image: Image.Image) -> None:
    cfg = {**feature_config(load_config()), "n_jobs": 1}
    batch = extract_features_batch([image, image], cfg)
    assert batch.shape[0] == 2
    assert np.array_equal(batch[0], extract_features(image, cfg))


def test_train_predict_evaluate_end_to_end(fake_root: Path, tmp_path: Path) -> None:
    config = load_config()
    config["paths"] = {
        "data": str(fake_root),
        "splits": str(tmp_path / "splits"),
        "models": str(tmp_path / "models"),
        "reports": str(tmp_path / "reports"),
    }
    config["baseline"]["n_jobs"] = 1
    config["baseline"]["search"] = {"svm": {"C": [1], "gamma": [0.001]}}
    ratios = {name: config["split"][name] for name in ("train", "val", "test")}
    save_splits(make_splits(fake_root, ratios, config["seed"]), tmp_path / "splits")

    model_path = train_baseline(config)
    assert model_path.exists()
    assert (tmp_path / "reports" / "metrics" / "baseline_tuning.csv").exists()

    classifier = BaselineClassifier(model_path, config)
    assert isinstance(classifier, Classifier)
    prediction = classifier.predict(Image.open(next(fake_root.rglob("*.jpg"))))
    assert isinstance(prediction, Prediction)
    assert prediction.model == "baseline"
    assert prediction.label in CLASSES
    assert set(prediction.probs) == set(CLASSES)
    assert sum(prediction.probs.values()) == pytest.approx(1.0)
    assert prediction.confidence == pytest.approx(max(prediction.probs.values()))

    metrics = evaluate_baseline(model_path, config, "val")
    assert set(metrics) == {"accuracy", "precision_macro", "recall_macro", "f1_macro"}
    assert all(0.0 <= v <= 1.0 for v in metrics.values())
