# Orchestration LangChain et interface Gradio

Propriétaire : **Omar** (lot 5, branche `feature/app`).

## Rôle

L'application assemble les composants des autres lots via des **outils** dans `src/tools/`,
sans dupliquer la logique métier (entraînement, RAG, génération restent dans leurs dossiers).

## Routage

| Scénario | Déclencheur UI | Outils appelés (ordre) |
|----------|----------------|------------------------|
| **A** Classification | Onglet A | `classify_baseline`, `classify_dl` + lecture `reports/metrics/*.json` |
| **B** Génération → classification | Onglet B | `generate_images`, puis `classify_baseline` et `classify_dl` sur chaque image |
| **C** Question + image | Onglet C | optionnel `classify_dl`, puis `ask_knowledge_base` avec `predicted_label` |

L'implémentation vit dans `src/app/orchestrator.py` (`Orchestrator`).

## LangChain

`src/tools/langchain_tools.py` expose les mêmes fonctions comme `StructuredTool`
(pour un agent LangChain futur ou pour la documentation du rapport).
L'UI Gradio appelle directement l'orchestrateur pour un comportement déterministe en démo.

## Stubs vs composants réels

- `configs/default.yaml` → `app.use_stubs: true` par défaut.
- Variable d'environnement `EUROSAT_USE_STUBS=0` force les vrais modules si les poids existent :
  - `models/baseline.joblib`
  - `models/dl.pt`
  - `models/generative.pt`
- `src/tools/_loaders.py` retombe sur les stubs si le fichier manque ou si le composant lève encore `NotImplementedError`.

## Gestion des erreurs

- Image ou question manquante : message utilisateur explicite, pas de crash Gradio.
- Échec d'un classifieur en scénario A : l'autre peut répondre ; avertissements listés.
- RAG en échec : `RagAnswer` avec `insufficient_evidence=True` et message d'erreur.
- Pas d'affirmation factuelle inventée lorsque le RAG signale des preuves insuffisantes.

## Lancer la démo

```bash
python -m src.app.app
```

Démo hors ligne : garder `app.use_stubs: true` (aucun Ollama ni GPU requis).

## Démo de secours

Enregistrer une capture vidéo des trois onglets avec les stubs avant la soutenance ;
relancer la même session si les modèles réels ne sont pas disponibles sur la machine de présentation.