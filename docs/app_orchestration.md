# Orchestration LangChain et interface Gradio

Propriétaire : **Omar** (lot 5, branche `feature/app`).

## Rôle

Chaque scénario est une **chaîne LangChain** (`langchain_core.runnables.RunnableLambda`)
qui appelle uniquement des **`StructuredTool.invoke()`** définis dans `langchain_tools.py`.
L'orchestrateur (`src/app/orchestrator.py`) ne court-circuite plus les outils.

## Routage

| Scénario | Enum `Scenario` | Chaîne | Outils LangChain (ordre) |
|----------|-----------------|--------|---------------------------|
| **A** | `CLASSIFICATION` | `_chain_classification` | `classify_baseline`, `classify_dl` |
| **B** | `GENERATION` | `_chain_generation_scoped` | `generate_images`, puis `classify_*` par image |
| **C** | `QUESTION` | `_chain_question` | `classify_dl` (optionnel), `ask_knowledge_base` |

Point d'entrée unique :

```python
orchestrator.handle(Scenario.CLASSIFICATION, image=...)
orchestrator.handle(Scenario.GENERATION, label=..., n=..., seed=...)
orchestrator.handle(Scenario.QUESTION, question=..., image=...)
```

Les handlers Gradio appellent `run_*`, qui délèguent à `handle()`.

## Stubs vs modèles entraînés

- `component_status.py` décrit chaque backend (`real` / `stub` + raison).
- Le bandeau Gradio liste **baseline, dl, generative, rag**.
- Chaque sortie d'outil JSON inclut `"backend": "real" | "stub"`.
- La comparaison baseline/DL n'affiche une **divergence** que entre modèles **réels** ;
  si l'un est en stub, un message explicite remplace une fausse divergence.

Configuration :

- `app.use_stubs: false` par défaut (`configs/default.yaml`).
- `EUROSAT_USE_STUBS=1` ou `app.use_stubs: true` force tous les stubs (démo hors ligne).

## Gestion des erreurs

- Entrées manquantes, échec d'un outil : message Markdown, pas de crash Gradio.
- RAG : `insufficient_evidence` + backend affiché.

## Lancer la démo

```bash
python -m src.app.app
```