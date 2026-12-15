"""Inference with the trained deep learning model (implements ``interfaces.Classifier``)."""

from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.data.classes import CLASSES
from src.data.transforms import get_eval_transform
from src.dl.model import build_model
from src.dl.train import get_device
from src.interfaces import Prediction


class DLClassifier:
    """Deep learning classifier loaded from a checkpoint."""

    def __init__(self, checkpoint: Path, config: dict[str, Any]) -> None:
        self.config = config
        self.device = get_device()
        self.image_size = int(config.get("image_size", 64))
        self.transform = get_eval_transform(self.image_size)

        ckpt_path = Path(checkpoint)
        payload = torch.load(ckpt_path, map_location=self.device)

        model_cfg = dict(config)
        merged_dl = dict(config.get("dl", {}))
        if isinstance(payload, dict) and "dl_config" in payload and payload["dl_config"]:
            merged_dl.update(payload["dl_config"])
            state_dict = payload["model_state_dict"]
        else:
            state_dict = payload

        # Do not download pretrained weights at inference time; state_dict is loaded below.
        merged_dl["pretrained"] = False
        model_cfg["dl"] = merged_dl

        self.model = build_model(model_cfg).to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def predict(self, image: Image.Image) -> Prediction:
        """Classify one PIL RGB image."""
        rgb_image = image.convert("RGB")
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()

        probs = {
            class_name: float(prob) for class_name, prob in zip(CLASSES, probabilities, strict=True)
        }
        best_label = max(probs, key=probs.get)
        confidence = float(probs[best_label])

        return Prediction(
            model="dl",
            label=best_label,
            confidence=confidence,
            probs=probs,
        )
