"""Read evaluation JSON files produced on the test set."""

from __future__ import annotations

import json
from typing import Any

from src.config import load_config, resolve_path


def load_metrics(models: tuple[str, ...] = ("baseline", "dl")) -> dict[str, Any]:
    """Load ``reports/metrics/<model>.json`` when present."""
    config = load_config()
    reports = resolve_path(config, "reports")
    out: dict[str, Any] = {}
    for name in models:
        path = reports / "metrics" / f"{name}.json"
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                out[name] = json.load(f)
    return out


def format_metrics_markdown(metrics: dict[str, Any]) -> str:
    """Format loaded metrics for display in Gradio (scenario A)."""
    if not metrics:
        return (
            "_Métriques test non disponibles._ "
            "Elles apparaîtront ici une fois `baseline.json` et `dl.json` "
            "dans `reports/metrics/`."
        )
    lines = ["### Métriques sur le jeu de test", ""]
    for model, data in metrics.items():
        lines.append(f"**{model}**")
        for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
            if key in data:
                lines.append(
                    f"- {key}: `{data[key]:.4f}`"
                    if isinstance(data[key], float)
                    else f"- {key}: `{data[key]}`"
                )
        lines.append("")
    return "\n".join(lines).strip()
