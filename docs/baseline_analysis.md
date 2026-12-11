# Baseline ML : analyse (matériau pour le rapport)

> Chiffres de **validation** (4 050 images). Les chiffres de **test** seront ajoutés après
> l'évaluation finale unique (`python -m src.baseline.evaluate --split test --final`, prévue le 30/12).

## Méthode

- **Descripteurs** (397 valeurs par image, `src/baseline/features.py`), choisis d'après l'EDA :
  - couleur (60) : histogrammes R/G/B (16 bins) + moyenne/écart-type en RGB et HSV ;
  - texture (13) : histogramme LBP uniforme (10 bins), contraste du gris, densité de contours (Sobel) ;
  - structure (324) : HOG (9 orientations, cellules de 16×16 px, blocs de 2×2).
- **Classifieur** : standardisation des descripteurs puis SVM à noyau RBF.
- **Réglage sur la validation uniquement** : 19 candidats (SVM : C ∈ {3, 10, 30, 100} × γ ∈
  {0,0003 ; 0,001 ; 0,003}, régression logistique, forêt aléatoire). Critère : F1 macro.
  Détail dans `reports/metrics/baseline_tuning.csv`. Meilleur : **SVM, C = 10, γ = 0,001**.
- Probabilités : calibration de Platt (sigmoïde, 5 plis) pour remplir `Prediction.probs`.

## Résultats (validation)

| Modèle | Accuracy | F1 macro |
|---|---|---|
| SVM RBF (C = 10, γ = 0,001) | 0,904 | 0,900 |
| Régression logistique (C = 0,1) | 0,886 | 0,882 |
| Forêt aléatoire (400 arbres, profondeur 30) | 0,874 | 0,868 |

Évaluation du modèle retenu sur la validation : accuracy 0,905 · précision macro 0,902 ·
rappel macro 0,901 · F1 macro 0,902 (`reports/metrics/baseline_val.json`, matrice de confusion dans
`reports/figures/baseline_val_confusion.png`).

**Apport de chaque bloc de descripteurs** (SVM fixe C = 30, γ = 0,001 ; `baseline_ablation.csv`) :

| Descripteurs | Nb | F1 macro |
|---|---|---|
| couleur seule | 60 | 0,767 |
| texture seule | 13 | 0,763 |
| HOG seul | 324 | 0,702 |
| couleur + texture | 73 | 0,881 |
| couleur + texture + HOG | 397 | 0,897 |

## Forces

- **Rapide et simple** : extraction ~1 ms par image, entraînement du SVM ~30 s sur CPU, aucun GPU.
- **Déjà solide** : ~90 % d'accuracy avec seulement 397 descripteurs lisibles.
- **Interprétable** : l'ablation montre que couleur et texture sont complémentaires (0,77 → 0,88 une
  fois combinées) et que HOG ajoute encore ~1,6 point.
- Les classes à signature visuelle forte sont presque parfaites : SeaLake (F1 0,987), Forest (0,982),
  Residential (0,968), Industrial (0,949).

## Limites

- **Highway (F1 0,80), PermanentCrop (0,83) et River (0,83)** sont les plus faibles. Les confusions
  principales sont Highway ↔ River (39 + 30 erreurs sur la validation : une route et un cours d'eau
  sont deux bandes fines et sombres sur un fond de champs), PermanentCrop → HerbaceousVegetation (24),
  AnnualCrop → River (19) et Pasture → HerbaceousVegetation (17).
- **Descripteurs figés** : le HOG décrit des orientations globales, mais la baseline ne « voit » pas
  les formes comme un CNN ; une bande fine et inclinée n'est pas distinguée par sa forme précise.
- **Pas invariante à la rotation** : HOG et LBP ne sont pas invariants aux rotations ; la baseline est
  entraînée sans augmentation (alors que le classifieur DL en utilise).
- **Coût du SVM** en O(n²) : acceptable à 19 000 images, mais ne passerait pas à l'échelle sans
  approximation.
- Les confiances (Platt) restent approximatives ; ne pas les lire comme des probabilités exactes.
- Le F1 de validation est légèrement optimiste, car le modèle a été choisi sur cette même validation :
  seul le test donnera l'estimation honnête.
