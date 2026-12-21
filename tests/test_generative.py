"""Tests of the generative model: shapes, conditioning, training step, text parsing, evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from src.config import load_config
from src.data.classes import CLASSES, NUM_CLASSES
from src.generative.evaluate import (
    EVAL_PROMPTS,
    diversity,
    evaluate_generator,
    generation_plan,
    score_images,
)
from src.generative.generate import ConditionalGenerator, parse_label
from src.generative.model import build_discriminator, build_generative_model
from src.generative.train import augment, train_gan
from src.interfaces import GenerationResult, Generator, Prediction

TINY = {"generative": {"z_dim": 16, "g_channels": 4, "d_channels": 4, "epochs": 1, "batch_size": 8}}


def tiny_config() -> dict:
    return {**load_config(), **TINY}


def test_generator_and_discriminator_shapes() -> None:
    config = tiny_config()
    gen, disc = build_generative_model(config), build_discriminator(config)
    y = torch.arange(NUM_CLASSES)
    images = gen(torch.randn(NUM_CLASSES, 16), y)
    assert images.shape == (NUM_CLASSES, 3, 64, 64)
    assert images.min() >= -1 and images.max() <= 1  # tanh: same range as transforms.py
    assert disc(images, y).shape == (NUM_CLASSES,)


def test_class_changes_the_output() -> None:
    gen = build_generative_model(tiny_config()).eval()
    z = torch.randn(1, 16)
    with torch.no_grad():
        a = gen(z, torch.tensor([0]))
        b = gen(z, torch.tensor([1]))
    assert not torch.allclose(a, b)  # same noise, other class -> other image


def test_augment_keeps_shape_and_pixels() -> None:
    batch = torch.rand(6, 3, 64, 64)
    out = augment(batch)
    assert out.shape == batch.shape
    # flips and 90 degree rotations only move pixels around
    assert torch.allclose(out.sum(dim=(1, 2, 3)), batch.sum(dim=(1, 2, 3)))


@pytest.fixture()
def checkpoint(tmp_path: Path) -> Path:
    config = tiny_config()
    images = torch.rand(32, 3, 64, 64) * 2 - 1
    labels = torch.arange(32) % NUM_CLASSES
    return train_gan(config, images, labels, out_dir=tmp_path, log_path=tmp_path / "log.csv")


def test_training_writes_a_loadable_generator(checkpoint: Path) -> None:
    assert (checkpoint.parent / "log.csv").read_text().count("\n") == 2  # header + 1 epoch
    generator = ConditionalGenerator(checkpoint, load_config())
    assert isinstance(generator, Generator)
    result = generator.generate("Forest", 3, seed=7)
    assert isinstance(result, GenerationResult)
    assert len(result.images) == 3 and result.images[0].size == (64, 64)
    again = generator.generate("Forest", 3, seed=7)
    assert result.images[0].tobytes() == again.images[0].tobytes()  # reproducible


def test_generate_from_text(checkpoint: Path) -> None:
    generator = ConditionalGenerator(checkpoint, load_config())
    assert generator.generate_from_text("une rivière en été", 2, 0).label == "River"
    with pytest.raises(ValueError):
        generator.generate_from_text("un chat", 2, 0)


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Génère une forêt", "Forest"),
        ("Generate 4 images of a lake", "SeaLake"),
        ("des vergers", "PermanentCrop"),
        ("des cultures permanentes près d'un village", "PermanentCrop"),
        ("une zone industrielle", "Industrial"),
        ("une autoroute", "Highway"),
        ("des champs de blé", "AnnualCrop"),
        ("un pâturage", "Pasture"),
        ("HerbaceousVegetation", "HerbaceousVegetation"),
        ("a residential area", "Residential"),
        ("la mer", "SeaLake"),
        ("un fleuve", "River"),
        ("bonjour, mais rien de précis", None),
    ],
)
def test_parse_label(text: str, label: str | None) -> None:
    assert parse_label(text) == label


class OracleClassifier:
    """Always predicts the class whose name is stored in the image info (test helper)."""

    def predict(self, image: Image.Image) -> Prediction:
        label = image.info["label"]
        return Prediction("oracle", label, 1.0, {c: float(c == label) for c in CLASSES})


class TaggingGenerator:
    """Blank images tagged with their class, so the oracle classifies them perfectly."""

    def generate(self, label: str, n: int, seed: int) -> GenerationResult:
        images = []
        for _ in range(n):
            image = Image.new("RGB", (64, 64))
            image.info["label"] = label
            images.append(image)
        return GenerationResult(images, label, label, seed)


def test_evaluate_generator_with_perfect_classifier() -> None:
    config = {**load_config(), "generative": {"eval": {"n_per_class": 2, "seed": 0}}}
    metrics = evaluate_generator(TaggingGenerator(), OracleClassifier(), config)
    assert metrics["accuracy"] == 1.0
    assert metrics["accuracy_River"] == 1.0


def test_score_images_counts_errors() -> None:
    images = TaggingGenerator().generate("Forest", 2, 0).images
    images[1].info["label"] = "River"  # the "classifier" will say River for this one
    scores = score_images(OracleClassifier(), {"Forest": images})
    assert scores["accuracy"] == 0.5
    assert scores["confusion_matrix"][CLASSES.index("Forest")][CLASSES.index("River")] == 1


def test_eval_prompts_map_to_their_class() -> None:
    assert set(EVAL_PROMPTS) == set(CLASSES)
    for name, prompt in EVAL_PROMPTS.items():
        assert parse_label(prompt) == name


def test_generation_plan_records_prompt_and_seed() -> None:
    plan = generation_plan(seed=5)
    assert plan["Forest"] == {"prompt": EVAL_PROMPTS["Forest"], "seed": 5 + CLASSES.index("Forest")}


def test_diversity_is_zero_for_identical_images() -> None:
    same = TaggingGenerator().generate("Forest", 4, 0).images
    noisy = [Image.effect_noise((64, 64), 60).convert("RGB") for _ in range(4)]
    assert diversity({"Forest": same})["mean"] == 0.0
    assert diversity({"Forest": noisy})["mean"] > 0.1
