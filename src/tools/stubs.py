"""Stub components used until teammates merge real models on main."""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image, ImageDraw

from src.data.classes import CLASSES, NUM_CLASSES
from src.interfaces import GenerationResult, Prediction, RagAnswer

_CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "AnnualCrop": (180, 160, 60),
    "Forest": (30, 100, 40),
    "HerbaceousVegetation": (120, 180, 80),
    "Highway": (90, 90, 90),
    "Industrial": (140, 70, 70),
    "Pasture": (160, 200, 100),
    "PermanentCrop": (200, 150, 50),
    "Residential": (200, 100, 100),
    "River": (50, 100, 200),
    "SeaLake": (40, 80, 180),
}


def _stable_index(seed_material: str) -> int:
    digest = hashlib.sha256(seed_material.encode()).hexdigest()
    return int(digest[:8], 16) % NUM_CLASSES


def _softmax_scores(scores: np.ndarray) -> dict[str, float]:
    exp = np.exp(scores - scores.max())
    probs = exp / exp.sum()
    return {name: float(probs[i]) for i, name in enumerate(CLASSES)}


class StubClassifier:
    """Heuristic classifier for local demos without trained weights."""

    def __init__(self, model: str) -> None:
        self._model = model

    def predict(self, image: Image.Image) -> Prediction:
        rgb = image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32)
        mean = arr.mean(axis=(0, 1))
        material = f"{self._model}:{mean.tobytes().hex()}:{rgb.size}"
        idx = _stable_index(material)
        scores = np.zeros(NUM_CLASSES, dtype=np.float32)
        scores[idx] = 2.5
        scores += (mean / 255.0).mean() * 0.3
        probs = _softmax_scores(scores)
        label = CLASSES[idx]
        return Prediction(
            model=self._model,
            label=label,
            confidence=probs[label],
            probs=probs,
        )


class StubGenerator:
    """Produces simple class-colored tiles as placeholder generated images."""

    def generate(self, label: str, n: int, seed: int) -> GenerationResult:
        if label not in CLASSES:
            raise ValueError(f"Classe inconnue : {label}")
        base = _CLASS_COLORS.get(label, (128, 128, 128))
        images: list[Image.Image] = []
        for i in range(n):
            img = Image.new("RGB", (64, 64), base)
            draw = ImageDraw.Draw(img)
            offset = (seed + i * 17) % 40
            draw.rectangle((8 + offset % 10, 8, 56, 56), outline=(255, 255, 255))
            draw.text((10, 24), label[:4], fill=(255, 255, 255))
            images.append(img)
        prompt = f"stub generate label={label} n={n} seed={seed}"
        return GenerationResult(images=images, prompt=prompt, label=label, seed=seed)


class StubRag:
    """Returns a canned answer when Ollama / the vector store is not ready."""

    def ask(self, question: str, predicted_label: str | None = None) -> RagAnswer:
        q = question.strip()
        if not q:
            return RagAnswer(
                answer="Veuillez poser une question sur l'occupation des sols ou Sentinel-2.",
                sources=[],
                insufficient_evidence=True,
            )
        label_hint = f" (classe prédite : {predicted_label})" if predicted_label else ""
        answer = (
            f"[Mode démo — RAG non branché]{label_hint} "
            f"Je n'ai pas accès à la base documentaire pour l'instant. "
            f"Question reçue : « {q} ». "
            "Lancez `python -m src.rag.ingest` une fois Abbas a fusionné le composant RAG."
        )
        return RagAnswer(
            answer=answer, sources=["stub://knowledge_base"], insufficient_evidence=True
        )
