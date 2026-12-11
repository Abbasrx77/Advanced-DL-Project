"""Inference with the trained baseline (implements ``interfaces.Classifier``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from PIL import Image

from src.baseline.features import extract_features
from src.data.classes import CLASSES
from src.interfaces import Prediction


class BaselineClassifier:
    """Baseline classifier loaded from disk.

    Args:
        model_path: Path to the saved model (``models/baseline.joblib``).
        config: Project configuration. The feature settings actually used are the ones saved
            with the model, so a later config change cannot silently break inference.
    """

    def __init__(self, model_path: Path, config: dict[str, Any]) -> None:
        saved = joblib.load(model_path)
        self.pipeline = saved["pipeline"]
        self.features_cfg = {**saved["features"], "n_jobs": 1}
        self.image_size = config["image_size"]

    def predict(self, image: Image.Image) -> Prediction:
        """Classify one PIL RGB image.

        Args:
            image: PIL RGB image.

        Returns:
            Prediction with ``model="baseline"``.
        """
        features = extract_features(image, self.features_cfg).reshape(1, -1)
        # predict_proba columns follow ``classes_``, i.e. the sorted integer labels 0..9,
        # which are exactly the indices of CLASSES.
        proba = self.pipeline.predict_proba(features)[0]
        probs = {
            CLASSES[int(i)]: float(p) for i, p in zip(self.pipeline.classes_, proba, strict=True)
        }
        label = max(probs, key=probs.get)
        return Prediction(model="baseline", label=label, confidence=probs[label], probs=probs)
