# Orchestration LangChain et interface Gradio

Propriétaire : **Omar** (lot 5, branche `feature/app`).

## Entrées

| Entrée | Routage |
|--------|---------|
| Onglets A / B / C | `Orchestrator.handle(Scenario, …)` → chaîne dédiée |
| Onglet **Assistant texte libre** | `intent_router.resolve_intent` → **`RunnableBranch`** → chaîne A/B/C |

Heuristiques (français) + option **`app.router_llm`** (Ollama) pour l'intention.

## Outils

`StructuredTool.invoke()` uniquement (`langchain_tools.py`). Le backend (`stub` / `real`) vient du **`LoadedComponent`** cache dans `_loaders.py` (invalidation si `mtime` du poids change).

## Stubs

- Bandeau : `format_status_banner()` sur `demo.load` à chaque ouverture.
- Pas de divergence baseline/DL si l'un des deux est stub.

## Fichiers clés

- `src/tools/langchain_chains.py` — chaînes et `build_free_text_router`
- `src/tools/intent_router.py` — détection d'intention
- `src/app/orchestrator.py` — assemblage Markdown
- `docs/pr_feature_app.md` — texte PR pour Abbas