"""Report whether each component uses trained weights or a stub."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from src.config import load_config, resolve_path
from src.tools._loaders import use_stubs

Backend = Literal["real", "stub"]


@dataclass(frozen=True)
class ComponentStatus:
    """Loaded backend for one team component."""

    name: str
    backend: Backend
    detail: str

    @property
    def is_stub(self) -> bool:
        return self.backend == "stub"


def _forced_stub_reason(config: dict[str, Any]) -> str | None:
    if use_stubs(config):
        return "stubs forcés (EUROSAT_USE_STUBS ou app.use_stubs)"
    return None


def status_baseline(config: dict[str, Any] | None = None) -> ComponentStatus:
    config = config or load_config()
    forced = _forced_stub_reason(config)
    if forced:
        return ComponentStatus("baseline", "stub", forced)
    path = resolve_path(config, "models") / "baseline.joblib"
    if not path.is_file():
        return ComponentStatus("baseline", "stub", f"poids absent ({path.name})")
    try:
        from src.baseline.predict import BaselineClassifier

        BaselineClassifier(path, config)
        return ComponentStatus("baseline", "real", str(path))
    except NotImplementedError:
        return ComponentStatus("baseline", "stub", "BaselineClassifier non implémenté")
    except Exception as exc:
        return ComponentStatus("baseline", "stub", f"baseline indisponible ({exc})")


def status_dl(config: dict[str, Any] | None = None) -> ComponentStatus:
    config = config or load_config()
    forced = _forced_stub_reason(config)
    if forced:
        return ComponentStatus("dl", "stub", forced)
    path = resolve_path(config, "models") / "dl.pt"
    if not path.is_file():
        return ComponentStatus("dl", "stub", f"poids absent ({path.name})")
    try:
        from src.dl.predict import DLClassifier

        DLClassifier(path, config)
        return ComponentStatus("dl", "real", str(path))
    except NotImplementedError:
        return ComponentStatus("dl", "stub", "DLClassifier non implémenté")
    except Exception as exc:
        return ComponentStatus("dl", "stub", f"DL indisponible ({exc})")


def status_generative(config: dict[str, Any] | None = None) -> ComponentStatus:
    config = config or load_config()
    forced = _forced_stub_reason(config)
    if forced:
        return ComponentStatus("generative", "stub", forced)
    path = resolve_path(config, "models") / "generative.pt"
    if not path.is_file():
        return ComponentStatus("generative", "stub", f"poids absent ({path.name})")
    try:
        from src.generative.generate import ConditionalGenerator

        ConditionalGenerator(path, config)
        return ComponentStatus("generative", "real", str(path))
    except NotImplementedError:
        return ComponentStatus("generative", "stub", "ConditionalGenerator non implémenté")
    except Exception as exc:
        return ComponentStatus("generative", "stub", f"génératif indisponible ({exc})")


def status_rag(config: dict[str, Any] | None = None) -> ComponentStatus:
    config = config or load_config()
    forced = _forced_stub_reason(config)
    if forced:
        return ComponentStatus("rag", "stub", forced)
    try:
        from src.rag.chain import RagPipeline

        RagPipeline(config)
        return ComponentStatus("rag", "real", "RagPipeline (src.rag.chain)")
    except NotImplementedError:
        return ComponentStatus("rag", "stub", "RagPipeline non implémenté")
    except Exception as exc:
        return ComponentStatus("rag", "stub", f"RAG indisponible ({exc})")


def all_component_statuses(config: dict[str, Any] | None = None) -> dict[str, ComponentStatus]:
    config = config or load_config()
    return {
        "baseline": status_baseline(config),
        "dl": status_dl(config),
        "generative": status_generative(config),
        "rag": status_rag(config),
    }


def format_backend_label(status: ComponentStatus) -> str:
    if status.is_stub:
        return f"**stub** — {status.detail}"
    return f"**modèle entraîné** — {status.detail}"


def format_status_banner(config: dict[str, Any] | None = None) -> str:
    statuses = all_component_statuses(config)
    lines = ["### État des composants", ""]
    for key in ("baseline", "dl", "generative", "rag"):
        st = statuses[key]
        lines.append(f"- **{key}** : {format_backend_label(st)}")
    if all(s.is_stub for s in statuses.values()):
        lines.append("")
        lines.append(
            "_Tous les composants sont en stub. Déposez les poids dans `models/` "
            "ou désactivez `app.use_stubs` / `EUROSAT_USE_STUBS`._"
        )
    elif any(s.is_stub for s in statuses.values()):
        lines.append("")
        lines.append(
            "_Certains résultats sont simulés (stub). "
            "Les comparaisons entre modèles ne portent que sur les backends « réels »._"
        )
    return "\n".join(lines)
