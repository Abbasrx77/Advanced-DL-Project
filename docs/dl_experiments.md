# Expériences Deep Learning — Classifieur EuroSAT (`feature/dl`)

## 1. Protocole et garde-fous
- **Jeu de données** : EuroSAT RGB ($64 \times 64$, 10 classes d'occupation des sols), splits stratifiés communs (`train` / `val` / `test`) avec `seed = 42`.
- **Anti-fuite** : toute la comparaison d'architectures et le réglage d'hyperparamètres sont effectués sur le split `val` (`val_f1_macro` en métrique principale). Le split `test` est réservé à l'évaluation finale unique prévue le **30/12** et protégé par l'option `--final` dans `src/dl/evaluate.py`.
- **Recherche systématique** : `python -m src.dl.train --tune` exécute une grille de configurations sur `val` et enregistre les résultats dans `reports/metrics/dl_tuning.csv`.

## 2. Choix de normalisation `[-1, 1]` et résolution `64x64` avec ResNet18
- **Normalisation dans `[-1, 1]`** : plutôt que d'appliquer les statistiques `(mean, std)` d'ImageNet, nous conservons la normalisation commune `(x - 0.5) / 0.5` (`[-1, 1]`) définie dans les transformations partagées du projet. Cela garantit une cohérence stricte entre l'entraînement, l'évaluation, l'évaluation du génératif et l'inférence dans l'application, tout en restant très performant (`0.9740` de F1 macro sur `val`).
- **Résolution `64x64` (carte finale `2x2` après `avgpool` / pooling)** : nous gardons la résolution native $64 \times 64$ d'EuroSAT sans sur-échantillonnage artificiel. Agrandir les images n'ajoute pas de véritable information spatiale haute fréquence sur des vignettes satellites de $64 \times 64$, tout en augmentant le coût mémoire et le temps d'inférence lors de la démo interactive.

## 3. Résultats sur la validation (`val`, `seed = 42`, 5 époques)
| Run | Architecture | Initialisation / Fine-tuning | Hyperparamètres | Accuracy (`val`) | F1 Macro (`val`) |
|---|---|---|---|---|---|
| 1 | `SimpleCNN` | De zéro (`3` blocs conv + pool) | `lr = 0.001`, `dropout = 0.2` | 81.98 % | 0.8098 |
| 2 | `ResNet18` | Pré-entraîné ImageNet (complet) | `lr = 0.0003`, `dropout = 0.2` | 95.78 % | 0.9568 |
| 3 (retenu) | `ResNet18` | Pré-entraîné ImageNet (complet) | `lr = 0.0001`, `dropout = 0.2` | **97.46 %** | **0.9740** |

- **Transfer learning** : `ResNet18` pré-entraîné sur ImageNet surpasse nettement `SimpleCNN` entraîné de zéro (+16,42 points de F1 macro), car les filtres convolutifs déjà appris généralisent efficacement aux motifs et textures satellites.
- **Taux d'apprentissage (`lr = 0.0001`)** : un pas d'apprentissage plus doux (`1e-4` plutôt que `3e-4`) adapte les poids au domaine satellite lors du fine-tuning complet sans déstabiliser les représentations pré-entraînées.
- **Comparaison avec la baseline ML (validation)** : le modèle DL retenu atteint `0.9740` de F1 macro contre `0.9015` pour la baseline ML en validation.
