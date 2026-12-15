# PR `feature/app` — description complète

## Composant

`app` (lot 5 — Omar). Relecteur : **Abbas**.

## Résumé

- **Gradio** : onglets A/B/C inchangés pour la soutenance + onglet **Assistant texte libre**.
- **LangChain** : chaque outil métier passe par `StructuredTool.invoke()` ; les scénarios sont des `RunnableLambda` ; le texte libre utilise `resolve_intent` puis **`RunnableBranch`** (heuristiques + routage Ollama optionnel via `app.router_llm`).
- **Transparence stubs** : les loaders renvoient `LoadedComponent` (instance + statut figé au chargement) avec invalidation cache si les poids changent (`mtime`) ; le bandeau est rafraîchi à chaque chargement de page Gradio.
- **Config** : noms de poids via `baseline.checkpoint_name`, `dl.checkpoint_name`, `generative.checkpoint_name` dans `configs/default.yaml`.

## Comment tester

```bash
pip install -r requirements.txt
ruff format . && ruff check .
pytest
python -m src.app.app
```

| Scénario | Test |
|----------|------|
| A | Image EuroSAT → comparaison baseline + DL + métriques JSON |
| B | Génération + classification ; erreur générateur → message Markdown |
| C | Question (+ image) → RAG avec sources |
| Texte libre | « Génère 3 images de forêt » → scénario **generation** (pas le RAG) |
| Stubs | `models/` vide → tout annoncé stub ; déposer `baseline.joblib` → recharger la page → baseline **réelle** sans redémarrer le process si nouveau fichier (invalidation cache) |

Démo hors ligne : `EUROSAT_USE_STUBS=1`

## Métriques

N/A (lecture de `reports/metrics/*.json` produits par les autres lots).

## Checklist

- [x] Routage LangChain (RunnableBranch + outils)
- [x] Backend affiché depuis loaders cache
- [x] `ruff` + `pytest` verts
- [x] Pas de données ni poids dans Git