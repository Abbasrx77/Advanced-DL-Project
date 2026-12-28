---
title: "Le jeu de données EuroSAT utilisé dans le projet"
url: document interne du projet
license: document du projet
accessed: 2026-12-27
classes: [AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake]
---

# Le jeu de données EuroSAT utilisé dans le projet

## Contenu

Le projet utilise la version RGB d'EuroSAT : 27 000 images du satellite Sentinel-2, réparties en 10 classes d'occupation des sols, avec 2 000 à 3 000 images par classe. Source : `README.md`.

Les 10 classes sont : AnnualCrop (cultures annuelles), Forest (forêt), HerbaceousVegetation (végétation herbacée), Highway (autoroute), Industrial (zone industrielle), Pasture (pâturage), PermanentCrop (cultures permanentes, comme les vergers et les vignes), Residential (quartier résidentiel), River (rivière), SeaLake (mer ou lac). Source : `src/data/classes.py`.

## Images

Chaque image mesure 64×64 pixels. À 10 m par pixel, elle couvre 640 m × 640 m au sol, soit environ 41 hectares. Un objet de moins de 10 m de large, comme une petite route, occupe donc moins d'un pixel.

Les images sont en RGB : seules trois des 13 bandes de Sentinel-2 sont utilisées, le rouge (bande 4), le vert (bande 3) et le bleu (bande 2). Le proche infrarouge n'est pas disponible : on ne peut donc pas calculer le NDVI à partir des images du projet.

## Nombre d'images par classe

- AnnualCrop : 3 000 images, dont 2 100 d'entraînement, 450 de validation et 450 de test.
- Forest : 3 000 images, dont 2 100 d'entraînement, 450 de validation et 450 de test.
- HerbaceousVegetation : 3 000 images, dont 2 100 d'entraînement, 450 de validation et 450 de test.
- Highway : 2 500 images, dont 1 750 d'entraînement, 375 de validation et 375 de test.
- Industrial : 2 500 images, dont 1 750 d'entraînement, 375 de validation et 375 de test.
- Pasture : 2 000 images, dont 1 400 d'entraînement, 300 de validation et 300 de test.
- PermanentCrop : 2 500 images, dont 1 750 d'entraînement, 375 de validation et 375 de test.
- Residential : 3 000 images, dont 2 100 d'entraînement, 450 de validation et 450 de test.
- River : 2 500 images, dont 1 750 d'entraînement, 375 de validation et 375 de test.
- SeaLake : 3 000 images, dont 2 100 d'entraînement, 450 de validation et 450 de test.

Pasture est la classe la moins représentée. Source : fichiers `splits/train.csv`, `splits/val.csv` et `splits/test.csv`.

## Découpage en train, validation et test

Le découpage est de 70 % pour l'entraînement (18 900 images), 15 % pour la validation (4 050 images) et 15 % pour le test (4 050 images). Il est stratifié : chaque classe est coupée avec les mêmes proportions. La graine aléatoire est 42 et les listes de fichiers sont figées dans `splits/`.

La validation sert à choisir les modèles et leurs réglages. Le test ne sert qu'à l'évaluation finale. Source : `configs/default.yaml` et `README.md`.
