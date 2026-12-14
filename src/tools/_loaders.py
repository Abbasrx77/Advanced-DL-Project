"""Lazy loaders: use real components when available, otherwise stubs."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from src.config import load_config, resolve_path
from src.interfaces import Classifier, Generator, RagSystem
from src.tools.stubs import StubClassifier, StubGenerator, StubRag


def _env_use_stubs() -> bool | None:
    raw = os.environ.get("EUROSAT_USE_STUBS", "").strip().lower()
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    return None


def use_stubs(config: dict[str, Any] | None = None) -> bool:
    """Whether to use stub implementations instead of team components."""
    forced = _env_use_stubs()
    if forced is not None:
        return forced
    if config is None:
        config = load_config()
    app_cfg = config.get("app") or {}
    if "use_stubs" in app_cfg:
        return bool(app_cfg["use_stubs"])
    return False


@lru_cache(maxsize=1)
def get_baseline_classifier() -> Classifier:
    config = load_config()
    if use_stubs(config):
        return StubClassifier("baseline")
    model_path = resolve_path(config, "models") / "baseline.joblib"
    if not model_path.is_file():
        return StubClassifier("baseline")
    try:
        from src.baseline.predict import BaselineClassifier

        return BaselineClassifier(model_path, config)
    except NotImplementedError:
        return StubClassifier("baseline")


@lru_cache(maxsize=1)
def get_dl_classifier() -> Classifier:
    config = load_config()
    if use_stubs(config):
        return StubClassifier("dl")
    checkpoint = resolve_path(config, "models") / "dl.pt"
    if not checkpoint.is_file():
        return StubClassifier("dl")
    try:
        from src.dl.predict import DLClassifier

        return DLClassifier(checkpoint, config)
    except NotImplementedError:
        return StubClassifier("dl")


@lru_cache(maxsize=1)
def get_generator() -> Generator:
    config = load_config()
    if use_stubs(config):
        return StubGenerator()
    checkpoint = resolve_path(config, "models") / "generative.pt"
    if not checkpoint.is_file():
        return StubGenerator()
    try:
        from src.generative.generate import ConditionalGenerator

        return ConditionalGenerator(checkpoint, config)
    except NotImplementedError:
        return StubGenerator()


@lru_cache(maxsize=1)
def get_rag_system() -> RagSystem:
    config = load_config()
    if use_stubs(config):
        return StubRag()
    try:
        from src.rag.chain import RagPipeline

        return RagPipeline(config)
    except NotImplementedError:
        return StubRag()
