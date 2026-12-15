"""Lazy loaders with cached components and stable backend metadata."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

from src.config import load_config, resolve_path
from src.interfaces import Classifier, Generator, RagSystem
from src.tools.component_status import ComponentStatus
from src.tools.stubs import StubClassifier, StubGenerator, StubRag

T = TypeVar("T")

_LOADED: dict[str, LoadedComponent[Any]] = {}


@dataclass(frozen=True)
class LoadedComponent(Generic[T]):
    """A component instance and the backend metadata captured at load time."""

    name: str
    component: T
    status: ComponentStatus

    @property
    def is_stub(self) -> bool:
        return self.status.is_stub


def _env_use_stubs() -> bool | None:
    raw = os.environ.get("EUROSAT_USE_STUBS", "").strip().lower()
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    return None


def use_stubs(config: dict[str, Any] | None = None) -> bool:
    """Whether stub implementations are forced for every component."""
    forced = _env_use_stubs()
    if forced is not None:
        return forced
    if config is None:
        config = load_config()
    app_cfg = config.get("app") or {}
    if "use_stubs" in app_cfg:
        return bool(app_cfg["use_stubs"])
    return False


def _model_path(config: dict[str, Any], section: str, default_name: str) -> Path:
    section_cfg = config.get(section) or {}
    filename = section_cfg.get("checkpoint_name", default_name)
    return resolve_path(config, "models") / filename


def _fingerprint(path: Path, forced_stubs: bool) -> tuple[Any, ...]:
    if forced_stubs:
        return ("stub-forced",)
    if path.is_file():
        stat = path.stat()
        return ("file", stat.st_mtime_ns, stat.st_size)
    return ("missing",)


_CACHE_FP: dict[str, tuple[Any, ...]] = {}


def _store(
    name: str, fingerprint: tuple[Any, ...], loaded: LoadedComponent[Any]
) -> LoadedComponent[Any]:
    _CACHE_FP[name] = fingerprint
    _LOADED[name] = loaded
    return loaded


def _maybe_reload(name: str, fingerprint: tuple[Any, ...]) -> bool:
    return _CACHE_FP.get(name) != fingerprint


def invalidate_component_cache() -> None:
    """Drop cached loaders (tests or hot-reload)."""
    _LOADED.clear()
    _CACHE_FP.clear()


def load_baseline() -> LoadedComponent[Classifier]:
    config = load_config()
    forced = use_stubs(config)
    path = _model_path(config, "baseline", "baseline.joblib")
    fp = _fingerprint(path, forced)
    if not _maybe_reload("baseline", fp):
        return _LOADED["baseline"]  # type: ignore[return-value]
    if forced:
        status = ComponentStatus(
            "baseline", "stub", "stubs forcés (EUROSAT_USE_STUBS ou app.use_stubs)"
        )
        comp: Classifier = StubClassifier("baseline")
    elif not path.is_file():
        status = ComponentStatus("baseline", "stub", f"poids absent ({path.name})")
        comp = StubClassifier("baseline")
    else:
        try:
            from src.baseline.predict import BaselineClassifier

            comp = BaselineClassifier(path, config)
            status = ComponentStatus("baseline", "real", str(path))
        except NotImplementedError:
            status = ComponentStatus("baseline", "stub", "BaselineClassifier non implémenté")
            comp = StubClassifier("baseline")
        except Exception as exc:
            status = ComponentStatus("baseline", "stub", f"baseline indisponible ({exc})")
            comp = StubClassifier("baseline")
    return _store("baseline", fp, LoadedComponent("baseline", comp, status))


def load_dl() -> LoadedComponent[Classifier]:
    config = load_config()
    forced = use_stubs(config)
    path = _model_path(config, "dl", "dl.pt")
    fp = _fingerprint(path, forced)
    if not _maybe_reload("dl", fp):
        return _LOADED["dl"]  # type: ignore[return-value]
    if forced:
        status = ComponentStatus("dl", "stub", "stubs forcés (EUROSAT_USE_STUBS ou app.use_stubs)")
        comp = StubClassifier("dl")
    elif not path.is_file():
        status = ComponentStatus("dl", "stub", f"poids absent ({path.name})")
        comp = StubClassifier("dl")
    else:
        try:
            from src.dl.predict import DLClassifier

            comp = DLClassifier(path, config)
            status = ComponentStatus("dl", "real", str(path))
        except NotImplementedError:
            status = ComponentStatus("dl", "stub", "DLClassifier non implémenté")
            comp = StubClassifier("dl")
        except Exception as exc:
            status = ComponentStatus("dl", "stub", f"DL indisponible ({exc})")
            comp = StubClassifier("dl")
    return _store("dl", fp, LoadedComponent("dl", comp, status))


def load_generative() -> LoadedComponent[Generator]:
    config = load_config()
    forced = use_stubs(config)
    path = _model_path(config, "generative", "generative.pt")
    fp = _fingerprint(path, forced)
    if not _maybe_reload("generative", fp):
        return _LOADED["generative"]  # type: ignore[return-value]
    if forced:
        status = ComponentStatus(
            "generative", "stub", "stubs forcés (EUROSAT_USE_STUBS ou app.use_stubs)"
        )
        comp = StubGenerator()
    elif not path.is_file():
        status = ComponentStatus("generative", "stub", f"poids absent ({path.name})")
        comp = StubGenerator()
    else:
        try:
            from src.generative.generate import ConditionalGenerator

            comp = ConditionalGenerator(path, config)
            status = ComponentStatus("generative", "real", str(path))
        except NotImplementedError:
            status = ComponentStatus("generative", "stub", "ConditionalGenerator non implémenté")
            comp = StubGenerator()
        except Exception as exc:
            status = ComponentStatus("generative", "stub", f"génératif indisponible ({exc})")
            comp = StubGenerator()
    return _store("generative", fp, LoadedComponent("generative", comp, status))


def load_rag() -> LoadedComponent[RagSystem]:
    config = load_config()
    forced = use_stubs(config)
    fp = ("rag", forced)
    if not _maybe_reload("rag", fp):
        return _LOADED["rag"]  # type: ignore[return-value]
    if forced:
        status = ComponentStatus("rag", "stub", "stubs forcés (EUROSAT_USE_STUBS ou app.use_stubs)")
        comp: RagSystem = StubRag()
    else:
        try:
            from src.rag.chain import RagPipeline

            comp = RagPipeline(config)
            status = ComponentStatus("rag", "real", "RagPipeline (src.rag.chain)")
        except NotImplementedError:
            status = ComponentStatus("rag", "stub", "RagPipeline non implémenté")
            comp = StubRag()
        except Exception as exc:
            status = ComponentStatus("rag", "stub", f"RAG indisponible ({exc})")
            comp = StubRag()
    return _store("rag", fp, LoadedComponent("rag", comp, status))


def get_baseline_classifier() -> Classifier:
    return load_baseline().component


def get_dl_classifier() -> Classifier:
    return load_dl().component


def get_generator() -> Generator:
    return load_generative().component


def get_rag_system() -> RagSystem:
    return load_rag().component


def all_loaded_statuses() -> dict[str, ComponentStatus]:
    return {
        "baseline": load_baseline().status,
        "dl": load_dl().status,
        "generative": load_generative().status,
        "rag": load_rag().status,
    }
