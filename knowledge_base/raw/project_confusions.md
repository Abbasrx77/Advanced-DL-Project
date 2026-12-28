---
title: "Confusions entre classes observées dans le projet"
url: document interne du projet
license: document du projet
accessed: 2026-12-27
classes: [AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake]
---

# Confusions entre classes observées dans le projet

## Lire les chiffres

Ce document présente les classes que nos modèles confondent le plus et les raisons probables de ces erreurs.

- Images réelles : 4050 images de validation, absentes de l'entraînement mais utilisées pour choisir les modèles. Le test set n'est pas utilisé ici.
- Baseline (SVM, modèle publié dans la Release v1-baseline) : 382 erreurs, accuracy 90,6 %, F1 macro 0,9020. Source : `reports/metrics/baseline_val_release.json`.
- DL (ResNet18) : 103 erreurs, accuracy 97,5 %, F1 macro 0,9740. Source : `reports/metrics/dl_val.json`.
- « A → B » signifie : image de la classe A, prédite B.

## Confusions sur les images réelles

## Highway et River

- Baseline : Highway → River : 39 sur 375 (10,4 %) ; River → Highway : 30 sur 375 (8,0 %).
- DL : Highway → River : 3 sur 375 (0,8 %) ; River → Highway : 8 sur 375 (2,1 %).
- Source : clé `confusion_matrix` de `reports/metrics/baseline_val_release.json` et `reports/metrics/dl_val.json`.

Sur une image de 64×64 pixels, à 10 m par pixel, une rivière (River) et une autoroute (Highway) se ressemblent beaucoup : ce sont deux bandes longues et étroites. La baseline résume l'image par des statistiques de couleur, de texture et de contours. Or les contours des deux classes sont proches, et la bande occupe trop peu de pixels pour que sa couleur pèse. Le DL s'en sort probablement mieux parce qu'il apprend des motifs qui combinent la forme, la couleur et la position des pixels.
## PermanentCrop et HerbaceousVegetation

- Baseline : PermanentCrop → HerbaceousVegetation : 23 sur 375 (6,1 %) ; HerbaceousVegetation → PermanentCrop : 15 sur 450 (3,3 %).
- DL : PermanentCrop → HerbaceousVegetation : 15 sur 375 (4,0 %) ; HerbaceousVegetation → PermanentCrop : 4 sur 450 (0,9 %).
- Source : clé `confusion_matrix` de `reports/metrics/baseline_val_release.json` et `reports/metrics/dl_val.json`.

Les rangs de vigne ou d'arbres fruitiers sont souvent espacés de moins de 10 m, soit moins d'un pixel : l'alignement qui caractérise une culture permanente (PermanentCrop) disparaît donc de l'image. Il reste une texture verte et brune, très proche de celle d'une végétation herbacée (HerbaceousVegetation). Le DL divise le total des erreurs par deux (19 contre 38), mais PermanentCrop → HerbaceousVegetation reste sa confusion la plus fréquente parmi les paires présentées ici. C'est probablement parce qu'aucune forme nette ne peut l'aider.

## AnnualCrop et River

- Baseline : AnnualCrop → River : 19 sur 450 (4,2 %) ; River → AnnualCrop : 14 sur 375 (3,7 %).
- DL : AnnualCrop → River : 1 sur 450 (0,2 %) ; River → AnnualCrop : 2 sur 375 (0,5 %).
- Source : clé `confusion_matrix` de `reports/metrics/baseline_val_release.json` et `reports/metrics/dl_val.json`.

Une parcelle cultivée (AnnualCrop) longue et sombre peut évoquer un cours d'eau. À l'inverse, une rivière (River) est souvent entourée de champs, qui occupent presque toute l'image. Les statistiques de la baseline décrivent alors surtout les champs, et peu la rivière. Le DL ne fait presque plus l'erreur (3 images contre 33), probablement parce qu'il repère le tracé de la rivière au lieu de résumer toute l'image.

## Highway et PermanentCrop

- Baseline : Highway → PermanentCrop : 16 sur 375 (4,3 %) ; PermanentCrop → Highway : 13 sur 375 (3,5 %).
- DL : Highway → PermanentCrop : 1 sur 375 (0,3 %) ; PermanentCrop → Highway : 2 sur 375 (0,5 %).
- Source : clé `confusion_matrix` de `reports/metrics/baseline_val_release.json` et `reports/metrics/dl_val.json`.

Une autoroute (Highway) traverse souvent des cultures, qui occupent bien plus de pixels qu'elle. De leur côté, les chemins et les bords de parcelles d'une culture permanente (PermanentCrop) dessinent aussi des lignes. Pour la baseline, les deux classes ont donc des couleurs et des contours proches. Le DL passe de 29 erreurs à 3, probablement parce qu'il distingue une route continue d'une simple limite de parcelle.

## Pasture et HerbaceousVegetation

- Baseline : Pasture → HerbaceousVegetation : 17 sur 300 (5,7 %) ; HerbaceousVegetation → Pasture : 10 sur 450 (2,2 %).
- DL : Pasture → HerbaceousVegetation : 5 sur 300 (1,7 %) ; HerbaceousVegetation → Pasture : 2 sur 450 (0,4 %).
- Source : clé `confusion_matrix` de `reports/metrics/baseline_val_release.json` et `reports/metrics/dl_val.json`.

Dans les deux cas, l'image montre surtout de l'herbe. La différence tient à l'usage du sol, pâturé (Pasture) ou laissé à la végétation naturelle (HerbaceousVegetation), et elle se voit peu d'en haut. Les couleurs et les textures sont donc proches, ce qui pénalise la baseline. Le DL réduit les erreurs de 27 à 7, probablement grâce à des indices plus fins, comme la régularité de la surface ou la présence de haies et de limites de parcelles.

## AnnualCrop et PermanentCrop

- Baseline : AnnualCrop → PermanentCrop : 10 sur 450 (2,2 %) ; PermanentCrop → AnnualCrop : 12 sur 375 (3,2 %).
- DL : AnnualCrop → PermanentCrop : 10 sur 450 (2,2 %) ; PermanentCrop → AnnualCrop : 5 sur 375 (1,3 %).
- Source : clé `confusion_matrix` de `reports/metrics/baseline_val_release.json` et `reports/metrics/dl_val.json`.

Une culture annuelle (AnnualCrop) est replantée chaque année, alors qu'une culture permanente (PermanentCrop) reste en place. Cette différence se joue dans le temps, et une image prise à une seule date ne la montre pas. Le DL fait mieux dans le sens PermanentCrop → AnnualCrop (5 erreurs contre 12), mais pas dans le sens AnnualCrop → PermanentCrop (10 erreurs pour chaque modèle). La limite vient donc probablement autant des données que du modèle.

## Fiabilité par classe

Rappel : part des images de la classe qui sont bien reconnues.

- AnnualCrop : baseline 91,8 %, DL 97,3 %.
- Forest : baseline 97,6 %, DL 99,6 %.
- HerbaceousVegetation : baseline 86,9 %, DL 97,3 %.
- Highway : baseline 78,7 %, DL 96,8 %.
- Industrial : baseline 93,3 %, DL 96,8 %.
- Pasture : baseline 88,3 %, DL 95,7 %.
- PermanentCrop : baseline 83,5 %, DL 94,1 %.
- Residential : baseline 97,3 %, DL 99,8 %.
- River : baseline 85,6 %, DL 96,5 %.
- SeaLake : baseline 98,4 %, DL 99,1 %.

Source : diagonale de `confusion_matrix` divisée par le nombre d'images de la classe, mêmes fichiers.

Le DL a un meilleur rappel que la baseline sur les dix classes. Ses deux points faibles sont PermanentCrop (94,1 %) et Pasture (95,7 %), dont les images ressemblent à d'autres surfaces végétales. Pour la baseline, la prudence s'impose surtout avec Highway (78,7 %) et PermanentCrop (83,5 %). En pratique, il est conseillé de comparer les deux modèles et de regarder leur confiance : un désaccord ou une confiance faible doit inciter à vérifier l'image.

## Images générées

Chaque classe compte 200 images générées. Le taux est la part reconnue comme la classe demandée.

- AnnualCrop : baseline 47,5 % (erreur principale : HerbaceousVegetation, 33 images) ; DL 48,5 % (erreur principale : SeaLake, 57 images).
- Forest : baseline 97,5 % (erreur principale : Pasture, 5 images) ; DL 100,0 %.
- HerbaceousVegetation : baseline 87,5 % (erreur principale : Residential, 10 images) ; DL 97,0 % (erreur principale : Residential, 3 images).
- Highway : baseline 0,0 % (erreur principale : HerbaceousVegetation, 195 images) ; DL 0,5 % (erreur principale : HerbaceousVegetation, 76 images).
- Industrial : baseline 5,0 % (erreur principale : Residential, 188 images) ; DL 8,0 % (erreur principale : Residential, 143 images).
- Pasture : baseline 63,5 % (erreur principale : Forest, 26 images) ; DL 60,5 % (erreur principale : HerbaceousVegetation, 35 images).
- PermanentCrop : baseline 42,5 % (erreur principale : HerbaceousVegetation, 111 images) ; DL 1,5 % (erreur principale : HerbaceousVegetation, 186 images).
- Residential : baseline 99,5 % (erreur principale : River, 1 image) ; DL 99,5 % (erreur principale : Pasture, 1 image).
- River : baseline 0,0 % (erreur principale : HerbaceousVegetation, 97 images) ; DL 0,0 % (erreur principale : Pasture, 129 images).
- SeaLake : baseline 97,5 % (erreur principale : AnnualCrop, 5 images) ; DL 100,0 %.

Au total : baseline 54,05 %, DL 51,55 %.

Source : `classifiers.<modèle>.generated.confusion_matrix` de `reports/metrics/generative_eval.json`.

Le DL reconnaît 96,8 % des vraies images Highway, mais seulement 0,5 % des images Highway générées. La baseline échoue aussi (0,0 %), et River donne 0,0 % avec les deux modèles. Le problème vient donc probablement surtout du générateur, qui rend mal les structures fines comme les routes et les rivières. Le cas de PermanentCrop est moins clair : la baseline en reconnaît 42,5 % et le DL 1,5 %. Comme les deux modèles ne sont pas d'accord, ces chiffres ne suffisent pas à dire si l'erreur vient du générateur ou du classifieur.
