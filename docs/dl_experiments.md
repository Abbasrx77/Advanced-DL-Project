# Lot 2 — Classifieur Deep Learning (EuroSAT)

## 1. Protocole expérimental

- **Jeu de données et découpage** : EuroSAT RGB (27 000 images Sentinel-2, $64 \times 64$ pixels, 10 classes), splits stratifiés figés (`splits/{train,val,test}.csv`) avec graine `seed = 42` :
  - `train` : 18 900 images (70 %)
  - `val` : 4 050 images (15 %) — sélection de l'architecture, des hyperparamètres et du meilleur checkpoint
  - `test` : 4 050 images (15 %) — réservé strictement à l'évaluation finale unique
- **Prétraitement (`src/data/transforms.py`)** : conversion en tenseur `float32` `(3, 64, 64)` normalisé dans `[-1, 1]` via `(x - 0.5) / 0.5`.
  - Entraînement (`get_train_transform`) : retournements horizontaux/verticaux aléatoires et rotations de 90° aléatoires (invariance géométrique des vues aériennes).
  - Validation / test / inférence (`get_eval_transform`) : transformation déterministe sans augmentation.
- **Entraînement (`src/dl/train.py`)** : perte `CrossEntropyLoss`, optimiseur `AdamW` (`weight_decay = 1e-4`), taille de batch `64`, sauvegarde automatique du meilleur checkpoint (`models/dl_best.pt`) selon le **F1-score macro** sur `val`.

## 2. Comparaison d'architectures et d'hyperparamètres (sur `val`, `seed = 42`)

| Run | Architecture | Initialisation | Hyperparamètres (5 époques) | Accuracy (`val`) | Precision macro (`val`) | Recall macro (`val`) | F1 macro (`val`) |
|---|---|---|---|---|---|---|---|
| 1 | `SimpleCNN` | De zéro (3 blocs Conv-BN-ReLU-Pool) | `lr = 0.001`, `dropout = 0.2` | 81.98 % | 0.8216 | 0.8142 | 0.8098 |
| 2 | `ResNet18` | Pré-entraîné ImageNet (fine-tuning complet) | `lr = 0.0003`, `dropout = 0.2` | 95.78 % | 0.9578 | 0.9565 | 0.9568 |
| 3 | `ResNet18` | Pré-entraîné ImageNet (fine-tuning complet) | `lr = 0.0001`, `dropout = 0.2` | **97.46 %** | **0.9752** | **0.9730** | **0.9740** |

## 3. Justification des choix

1. **Transfert d'apprentissage (`ResNet18` pré-entraîné) vs CNN entraîné de zéro (`SimpleCNN`)** :
   - Sur 5 époques, `ResNet18` surpasse `SimpleCNN` de **+16,42 points de F1 macro** (`0.9740` vs `0.8098`).
   - Les représentations visuelles apprises sur ImageNet (textures, contours, motifs spatiaux) transfèrent efficacement aux images satellite Sentinel-2 malgré leur résolution $64 \times 64$, tandis que `SimpleCNN` converge plus lentement et présente une perte de validation plus instable.
2. **Taux d'apprentissage (`lr = 0.0001` vs `lr = 0.0003`)** :
   - Réduire le taux d'apprentissage à `1e-4` stabilise le fine-tuning de l'ensemble du réseau et fait passer le F1 macro sur `val` de `0.9568` à **`0.9740`** (`val_loss = 0.0862` à l'époque 5).
