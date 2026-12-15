"""Unit tests for the deep learning classifier module."""

from pathlib import Path

import torch
from PIL import Image

from src.data.classes import CLASSES, NUM_CLASSES
from src.dl.model import build_model
from src.dl.predict import DLClassifier


def test_build_model_architectures() -> None:
    """Verify resnet18 and simple_cnn produce logits of shape (B, NUM_CLASSES)."""
    base_cfg = {
        "image_size": 64,
        "dl": {"dropout": 0.2, "pretrained": False, "freeze_backbone": False},
    }

    for arch in ("resnet18", "simple_cnn"):
        cfg = {**base_cfg, "dl": {**base_cfg["dl"], "arch": arch}}
        model = build_model(cfg)
        model.eval()
        dummy = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            out = model(dummy)
        assert out.shape == (2, NUM_CLASSES)


def test_dl_classifier_dummy_checkpoint(tmp_path: Path) -> None:
    """Verify DLClassifier works on a dummy checkpoint and returns valid probabilities."""
    cfg = {
        "image_size": 64,
        "dl": {
            "arch": "simple_cnn",
            "dropout": 0.2,
            "pretrained": False,
            "freeze_backbone": False,
        },
    }
    model = build_model(cfg)
    ckpt_path = tmp_path / "dummy_dl.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "dl_config": cfg["dl"],
            "seed": 42,
        },
        ckpt_path,
    )

    classifier = DLClassifier(checkpoint=ckpt_path, config=cfg)
    img = Image.new("RGB", (64, 64), color=(120, 140, 90))
    pred = classifier.predict(img)

    assert pred.model == "dl"
    assert pred.label in CLASSES
    assert set(pred.probs.keys()) == set(CLASSES)
    assert abs(sum(pred.probs.values()) - 1.0) < 1e-5
    assert 0.0 <= pred.confidence <= 1.0
