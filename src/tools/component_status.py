"""Format backend metadata attached to cached loaders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Backend = Literal["real", "stub"]


@dataclass(frozen=True)
class ComponentStatus:
    """Backend captured when a component was loaded."""

    name: str
    backend: Backend
    detail: str

    @property
    def is_stub(self) -> bool:
        return self.backend == "stub"


def format_backend_label(status: ComponentStatus) -> str:
    if status.is_stub:
        return f"**stub** — {status.detail}"
    return f"**modèle entraîné** — {status.detail}"


def format_status_banner() -> str:
    """Banner from currently cached loaders (call on each page load)."""
    from src.tools._loaders import all_loaded_statuses

    statuses = all_loaded_statuses()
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
