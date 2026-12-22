# Modèle génératif conditionnel (GAN) sur EuroSAT

Ce document explique, étape par étape, le modèle génératif du projet : ce qu'il fait, pourquoi
il est construit ainsi, comment l'entraîner, et comment on mesure la qualité des images
générées avec les classifieurs du projet.

## 1. Le besoin

Le sujet demande un modèle génératif (VAE, GAN ou diffusion) qui, à partir d'une demande
textuelle (« génère une forêt »), produit des images 64×64 de la classe demandée. On vérifie
ensuite la qualité en donnant ces images aux classifieurs du projet (baseline SVM et ResNet18)
et en mesurant le pourcentage classé dans la classe demandée.

## 2. Pourquoi un GAN conditionnel

| Famille | Avantages | Inconvénients pour nous |
|---------|-----------|-------------------------|
| VAE conditionnel | simple, entraînement stable | images floues : les textures (champs, toits) disparaissent, et les classifieurs reconnaissent mal les images floues |
| Diffusion conditionnelle | meilleure qualité et diversité | entraînement de plusieurs heures **sur GPU**, et des centaines de passes du réseau pour générer **une** image |
| **GAN conditionnel** | images nettes, génération en **une seule passe** | entraînement plus délicat (instabilités, effondrement de modes) |

Le projet tourne sur un portable sans GPU (CPU i7-1255U). La diffusion n'est pas réaliste dans
ces conditions. Le GAN donne des textures nettes, ce qui compte pour des images satellite, et
ses difficultés connues ont des solutions standard (voir section 4).

## 3. L'architecture (`src/generative/model.py`)

Un GAN, c'est deux réseaux qui s'affrontent :

- le **générateur** `G(z, y)` reçoit un bruit aléatoire `z` (128 nombres tirés d'une loi
  normale) et une classe `y`, et fabrique une image ;
- le **discriminateur** `D(x, y)` reçoit une image et une classe, et donne un score : élevé si
  c'est « une vraie image de cette classe », bas sinon.

`D` apprend à démasquer les fausses images, `G` apprend à tromper `D`. À la fin, `G` produit
des images que `D` ne distingue plus des vraies.

### Générateur

```
z (128) + embedding(y) (128)  ->  Linear  ->  carte 4×4×256
  -> UpBlock 8×8×128 -> UpBlock 16×16×64 -> UpBlock 32×32×32 -> UpBlock 64×64×32
  -> Conv 3×3 -> tanh  ->  image (3, 64, 64) dans [-1, 1]
```

- **UpBlock** = agrandissement ×2 (plus proche voisin) puis convolution 3×3. On évite les
  convolutions transposées, qui laissent des motifs en damier.
- **La classe entre à chaque étage** grâce à la **BatchNorm conditionnelle** : après
  normalisation, chaque classe a ses propres coefficients d'échelle (γ) et de décalage (β). La
  classe peut ainsi régler les couleurs et les textures à toutes les résolutions, pas
  seulement au début.
- **`tanh` en sortie** : les valeurs sont dans `[-1, 1]`, exactement la plage produite par
  `src/data/transforms.py` pour les vraies images. Vraies et fausses images vivent dans le même
  espace, et `tensor_to_pil` reconvertit les images générées en PIL.

### Discriminateur

```
image 64×64 -> Conv s2 32×32×32 -> 16×16×64 -> 8×8×128 -> 4×4×256
  -> minibatch-stddev (+1 canal) -> Conv 3×3 -> somme spatiale -> h (256)
  score = Linear(h) + <embedding(y), h>
```

- **Normalisation spectrale** sur toutes les couches : elle limite la « pente » de `D`, ce qui
  évite que ses gradients explosent et stabilise beaucoup l'entraînement (SNGAN, 2018).
- **Discriminateur à projection** (Miyato & Koyama, 2018) : le terme `<embedding(y), h>`
  mesure si les caractéristiques de l'image correspondent à la classe annoncée. `D` répond
  donc à « est-ce une vraie image **de cette classe** ? ». Une belle forêt présentée comme
  « River » est rejetée, ce qui force `G` à respecter la classe.
- **Couche minibatch-stddev** (ProGAN, 2018) : voir section 5, c'est la correction de
  l'effondrement de modes.

Taille : générateur 1,5 M de paramètres, discriminateur environ 1,3 M.

## 4. L'entraînement (`src/generative/train.py`)

Chaque pas d'entraînement prend un lot de 64 vraies images (du split **train** uniquement) :

1. **Pas du discriminateur** : `G` génère 64 fausses images avec les **mêmes classes** que le
   lot réel. `D` minimise la perte *hinge* `relu(1 - D(vraie)) + relu(1 + D(fausse))` :
   il pousse les vraies au-dessus de +1 et les fausses en dessous de -1.
2. **Pas du générateur** : `G` génère de nouvelles images et minimise `-D(fausse)`, c'est-à-dire
   cherche à obtenir un score élevé de `D`.

Les recettes de stabilité (standard dans SNGAN, SAGAN, BigGAN) :

| Réglage | Valeur | Pourquoi |
|---------|--------|----------|
| Perte | hinge | gradients plus stables que la perte logistique d'origine |
| Taux d'apprentissage (TTUR) | `lr_d = 4e-4`, `lr_g = 1e-4` | `D` doit rester un bon juge, il apprend plus vite |
| Adam | `betas = (0, 0.9)` | pas d'inertie sur le premier moment : réagit vite au jeu adverse |
| EMA des poids de `G` | `0.999` | on génère avec une moyenne mobile des poids : images plus propres, moins d'à-coups d'une époque à l'autre |
| Recalibrage BatchNorm | 50 lots | voir section 5 |
| Augmentation | retournements + rotations de 90° | mêmes transformations que `get_train_transform` : un champ tourné reste un champ |

Conventions du dépôt respectées : prétraitement de `src/data/transforms.py`
(`get_eval_transform`, valeurs dans `[-1, 1]`), classes de `src/data/classes.py`, splits figés
de `splits/`, graine 42, et tous les hyperparamètres dans la section `generative` de
`configs/default.yaml`. Le split **test n'est jamais utilisé**.

Commandes :

```bash
python -m src.generative.train            # 30 époques, écrit models/generator.pt
python -m src.generative.train --resume   # reprend après une interruption
```

Pendant l'entraînement, `models/generative_progress/epoch_XXX.png` montre une ligne par classe,
avec le même bruit à chaque époque, et `reports/metrics/generative_train_log.csv` garde les
pertes de chaque époque.

## 5. Un problème rencontré : l'effondrement de modes

Le premier entraînement (arrêté à l'époque 15) avait les bonnes couleurs par classe, mais les
8 images d'une même classe étaient **presque identiques** : le générateur ignorait le bruit `z`
et produisait une seule image « moyenne » par classe. C'est l'**effondrement de modes**
(*mode collapse*), le défaut le plus connu des GAN. Mesure : l'écart-type des pixels entre
images d'une même classe valait environ 0,03 (0,08 même en mode entraînement), contre 0,2 à
0,3 pour de vraies images.

Cause : `D` juge chaque image seule. Si une image moyenne de forêt le trompe, rien n'interdit à
`G` de la recopier à chaque fois.

Deux corrections :

1. **Couche minibatch-stddev dans `D`** : on calcule la variabilité des caractéristiques sur
   des groupes de 4 images et on l'ajoute comme canal supplémentaire. Un lot de copies a une
   variabilité anormalement faible, que `D` apprend à repérer. `G` est donc obligé de varier
   ses images.
2. **Recalibrage des statistiques BatchNorm** du générateur EMA avant chaque sauvegarde
   (« standing statistics », BigGAN). En mode génération, la BatchNorm utilise des moyennes
   mesurées pendant l'entraînement, mais sur les poids entraînés et non sur les poids EMA. On
   les remesure avec les poids EMA, sur 50 lots aléatoires.

Résultat : dès l'époque 3 du second entraînement, les images d'une même classe sont
différentes les unes des autres.

## 6. Du texte à la classe (`src/generative/generate.py`)

Le modèle est conditionné par l'**indice de classe**. Une demande en texte libre est d'abord
traduite en classe par `parse_label` :

- le texte est mis en minuscules et les accents sont retirés (« Forêt » devient « foret ») ;
- on cherche des mots-clés français et anglais pour chaque classe (forêt, bois, verger, vigne,
  autoroute, usine, lac, mer, fleuve, pâturage…), en mots entiers, pluriel accepté ;
- si plusieurs classes correspondent, le mot-clé le plus long gagne (« culture permanente »
  plutôt qu'un mot plus vague), puis le premier dans la phrase ;
- si aucune classe n'est reconnue, une erreur explicite liste les classes possibles.

Pour 10 classes, une table de mots-clés est fiable, transparente et ne demande aucun modèle
supplémentaire. Dans l'application, l'outil de génération (branche de l'app) peut appeler
`ConditionalGenerator.generate` avec un nom de classe ou `generate_from_text` avec la phrase
de l'utilisateur.

```bash
python -m src.generative.generate "une zone industrielle" --n 8 --seed 0
```

```python
from src.config import load_config
from src.generative.generate import ConditionalGenerator, default_checkpoint

config = load_config()
generator = ConditionalGenerator(default_checkpoint(config), config)
result = generator.generate_from_text("génère des vergers", n=4, seed=0)  # -> PermanentCrop
result.images  # 4 images PIL RGB 64×64 ; même graine = mêmes images
```

## 7. L'évaluation par les classifieurs (`src/generative/evaluate.py`)

Protocole :

1. Pour chaque classe, générer 200 images à partir d'une phrase en français (« une image
   satellite de rivière »…), qui passe par `parse_label` comme dans l'app. La graine est fixée
   par classe, donc les images sont reproductibles.
2. Donner chaque image au SVM (`models/baseline.joblib`) et au ResNet18 (`models/dl_best.pt`).
3. Mesurer le **% d'images classées dans la classe demandée**, globalement et par classe, avec
   la matrice de confusion (ligne = classe demandée, colonne = classe prédite).
4. **Référence** : appliquer exactement le même protocole à 200 **vraies** images de validation
   par classe. Cela donne le plafond de chaque classifieur : on ne peut pas reprocher au
   générateur des erreurs que le classifieur fait aussi sur de vraies images.

```bash
python -m src.generative.evaluate
```

Sorties : `reports/metrics/generative_eval.json`, `reports/figures/generative_samples.png`,
`reports/figures/generative_confusion_<classifieur>.png`,
`reports/figures/generative_correct_vs_plausible.png`.

## 8. Résultats

Entraînement final : 30 époques (8 850 pas), environ 5 minutes par époque sur CPU, soit
2 h 30 de calcul. Les pertes sont dans `reports/metrics/generative_train_log.csv` : elles
restent stables (perte de `D` vers 1,5, `D(vraie)` vers +0,35, `D(fausse)` vers -0,43), sans
divergence ni effondrement de `D`.

![Images générées](../reports/figures/generative_samples.png)

### Pourcentage d'images classées dans la classe demandée

200 images générées par classe (2 000 au total), graine 0. Référence : 200 vraies images de
validation par classe, même protocole.

| Classifieur | Images générées | Vraies images (val) | Confiance moyenne (générées) |
|-------------|-----------------|---------------------|------------------------------|
| Baseline SVM | **54,0 %** | 89,6 % | 0,51 |
| ResNet18 | **51,5 %** | 97,2 % | 0,52 |

Le hasard donnerait 10 %. Par classe (générées / vraies) :

| Classe | SVM | ResNet18 | Principale confusion (ResNet18) |
|--------|-----|----------|---------------------------------|
| AnnualCrop | 0,47 / 0,89 | 0,48 / 0,97 | SeaLake, HerbaceousVegetation |
| Forest | 0,97 / 0,98 | **1,00** / 1,00 | |
| HerbaceousVegetation | 0,88 / 0,84 | **0,97** / 0,96 | |
| Highway | 0,00 / 0,81 | 0,01 / 0,96 | HerbaceousVegetation, Residential |
| Industrial | 0,05 / 0,93 | 0,08 / 0,97 | Residential |
| Pasture | 0,64 / 0,90 | 0,60 / 0,94 | HerbaceousVegetation, Forest |
| PermanentCrop | 0,42 / 0,81 | 0,01 / 0,95 | HerbaceousVegetation |
| Residential | 0,99 / 0,97 | **0,99** / 0,99 | |
| River | 0,00 / 0,84 | 0,00 / 0,97 | Pasture |
| SeaLake | 0,97 / 0,99 | **1,00** / 0,98 | |

Matrices de confusion : `reports/figures/generative_confusion_baseline.png` et
`reports/figures/generative_confusion_dl.png`.

### Diversité : avant et après la correction de l'effondrement de modes

Écart-type de chaque pixel entre les 200 images d'une même classe, moyenné sur les pixels puis
sur les 10 classes (fonction `diversity` de `evaluate.py`, valeurs écrites dans
`generative_eval.json`) :

| | Diversité | % bien classé (SVM / ResNet18) |
|--|-----------|--------------------------------|
| 1er essai (effondré, époque 15) | 0,028 | 35,0 % / 34,4 % |
| Modèle final (époque 30) | 0,173 | 54,0 % / 51,5 % |
| Vraies images de validation | 0,232 | 89,6 % / 97,2 % |

La comparaison n'est pas parfaitement équitable (15 contre 30 époques), mais la diversité est
passée de presque rien à 75 % de celle des vraies images.

## 9. Analyse

**Ce qui marche.** Les classes définies par une **couleur et une texture** sont très bien
générées : Forest, SeaLake, Residential et HerbaceousVegetation sont reconnues à 97-100 % par
le ResNet18, autant que les vraies images. Le conditionnement par classe fonctionne donc : on
demande une forêt, on obtient une forêt.

**Mais « bien classée » ne veut pas dire « réaliste ».** La métrique demandée par le sujet
mesure si le classifieur retrouve la classe demandée, pas si l'image ressemble à une vraie
photo satellite. Les deux divergent dans les deux sens :

![Bien classée ou réaliste](../reports/figures/generative_correct_vs_plausible.png)

- *Bien classées mais peu réalistes* (1re ligne de la figure) : beaucoup de forêts et de lacs
  générés sont des aplats presque unis, vert sombre ou bleu nuit, sans relief ni rivage. Le
  ResNet18 les reconnaît pourtant à 100 %, car la couleur moyenne lui suffit pour ces deux
  classes. Les vraies forêts (2e ligne) ont du relief, des ombres et des lisières, et les vrais
  lacs montrent souvent une côte. Pour Forest et SeaLake, les 100 % surestiment donc la qualité.
- *Mal classées mais plausibles* (3e ligne) : plusieurs échecs ressemblent à de vrais paysages,
  simplement pas à la classe demandée. Le « Highway » ressemble à une végétation herbacée avec
  une ébauche de croisement, le « PermanentCrop » à un terrain ocre de garrigue, le « Pasture »
  à une lisière de forêt : un humain hésiterait aussi. D'autres échecs ne sont pas plausibles :
  la « River » bleue unie et l'« AnnualCrop » gris uni ne ressemblent à rien de précis, et
  l'« Industrial » a la bonne texture mais aucun bâtiment lisible, à côté d'une vraie zone
  résidentielle (4e ligne) bien plus structurée.

Le taux de bonne classification mesure donc la **fidélité à la classe**, pas le **réalisme**.
Pour mesurer le réalisme, il faudrait une métrique comme la FID (distance entre les
statistiques des vraies et des fausses images dans un réseau pré-entraîné), ou une évaluation
à l'œil sur un échantillon, comme ici.

**Ce qui ne marche pas.** Les classes définies par une **structure géométrique** échouent :

- *Highway* et *River* (0-1 %) sont des **objets fins et linéaires** (une route, un cours d'eau
  qui traverse l'image). Le générateur reproduit le fond (champs, prairie) mais pas la ligne :
  on voit parfois une ébauche de croisement, trop floue pour un classifieur. Les images sont
  alors classées comme le fond : Pasture, HerbaceousVegetation.
- *Industrial* (5-8 %) : les images ont les bonnes couleurs mais pas les grands bâtiments aux
  toits plats, et la classe a gardé un effondrement partiel (plusieurs images quasi
  identiques). Elles ressemblent à du Residential, qui partage les mêmes teintes grises.
- *PermanentCrop* (1 % ResNet18, 42 % SVM) : les rangées régulières de vergers et vignes ne
  sont pas reproduites. Le SVM, qui regarde surtout les couleurs, se laisse plus souvent
  convaincre que le ResNet18, sensible aux motifs.
- *AnnualCrop* (47-48 %) : les parcelles ocre sont bien là, mais certaines images sont
  uniformes (bleu-gris), d'où la confusion avec SeaLake.

**Pourquoi.** Dessiner une ligne continue sur 64 pixels demande au générateur de coordonner des
pixels éloignés. Notre générateur est petit (1,5 M de paramètres, largeur 32) et n'a vu que
8 850 pas d'entraînement, faute de GPU : il apprend d'abord les statistiques locales (couleur,
grain), puis les structures globales bien plus tard. C'est le comportement classique des GAN
convolutifs.

**Ce que ça veut dire pour le projet.** Environ la moitié des images générées est reconnue,
contre 10 % au hasard ; c'est honnête pour un GAN entraîné 2 h 30 sur CPU. Le générateur est
utilisable dans l'application pour les classes de texture, mais il faut signaler à
l'utilisateur que Highway, River, Industrial et PermanentCrop sont peu fiables.

## 10. Pistes d'amélioration

Par ordre de rapport gain/effort :

1. **Entraîner plus longtemps et plus large sur GPU** (Google Colab gratuit) : 100 époques avec
   `g_channels: 64`. Rien à changer dans le code, seulement la config. C'est le levier principal.
2. **Ajouter une perte de classification auxiliaire (AC-GAN)** : une tête de `D` prédit la
   classe et `G` est puni si ses images ne sont pas reconnues. Cela pousse directement la
   métrique, mais avec un risque de « tricher » (images faciles à classer mais peu réalistes).
3. **Couche d'auto-attention (SAGAN)** à la résolution 32×32 : elle relie des pixels éloignés,
   exactement ce qui manque pour les routes et les rivières.
4. **Passer à un modèle de diffusion** si un GPU est disponible : meilleure couverture de toutes
   les classes, au prix d'une génération beaucoup plus lente.

## 11. Reproduire

Poids du générateur final : Release
[`v1-generative`](https://github.com/Abbasrx77/Advanced-DL-Project/releases/tag/v1-generative)
(`generator.pt`, 5,9 Mo), à placer dans `models/generator.pt`.

L'évaluation passe par la chaîne complète texte → classe → image : chaque classe est générée à
partir d'une phrase en français (« une image satellite de rivière »…). Le prompt et la graine de
chaque classe sont écrits dans `generative_eval.json` (clé `generation`), donc
`generate_from_text(prompt, 200, graine)` régénère exactement les images évaluées.

```bash
python -m src.data.download
python -m src.generative.train          # environ 2 h 30 sur CPU ; --resume après interruption
python -m src.baseline.train            # si models/baseline.joblib manque
python -m src.generative.evaluate       # utilise models/baseline.joblib et models/dl_best.pt
python -m src.generative.generate "une forêt" --n 8
pytest tests/test_generative.py
```

Graine 42 pour l'entraînement, graine 0 pour l'évaluation, configuration
`configs/default.yaml` (section `generative`). Le split test n'est jamais utilisé.
