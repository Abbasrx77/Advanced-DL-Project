# EuroSAT Assistant

Projet du module ISEP IG.3513 : assistant IA multimodal sur le dataset
[EuroSAT](https://arxiv.org/abs/1709.00029) (images satellite Sentinel-2 RGB, 64×64, 10 classes).

L'assistant permet de :
- **classer** une image satellite (baseline classique et modèle deep learning) ;
- **générer** des images synthétiques d'une classe donnée (modèle génératif conditionnel) ;
- **répondre à des questions** sur l'occupation des sols à partir d'une base documentaire (RAG) ;
- **orchestrer** ces outils depuis une interface unique.

> Le dépôt contient pour l'instant l'infrastructure du projet : les composants sont à implémenter.

## Stack

| Composant | Outils |
|-----------|--------|
| Baseline | scikit-image (features), scikit-learn (classifieur) |
| Classifieur DL | PyTorch, torchvision |
| Modèle génératif | PyTorch (VAE, GAN ou diffusion) |
| LLM et embeddings | Ollama (en local) |
| RAG et orchestration | LangChain, Chroma |
| Interface | Gradio |

## Arborescence

```
.
├── configs/default.yaml     # configuration unique (graine, chemins, hyperparamètres)
├── splits/                  # splits train/val/test figés (versionnés)
├── data/                    # dataset EuroSAT (ignoré par Git)
├── models/                  # poids entraînés (ignorés par Git)
├── notebooks/               # exploration (EDA, analyses)
├── knowledge_base/
│   ├── raw/                 # documents sources du RAG
│   └── sources.md           # référence et licence de chaque document
├── reports/
│   ├── figures/             # figures du rapport
│   └── metrics/             # métriques produites par les scripts d'évaluation
├── docs/                    # documentation complémentaire
├── src/
│   ├── config.py            # chargement de la configuration
│   ├── interfaces.py        # contrats entre composants (Prediction, Classifier, ...)
│   ├── data/                # classes, téléchargement, splits, transformations, datasets
│   ├── baseline/            # features + classifieur classique
│   ├── dl/                  # classifieur deep learning
│   ├── generative/          # modèle génératif conditionnel
│   ├── rag/                 # ingestion, retriever, chaîne RAG
│   ├── tools/               # composants exposés comme outils
│   └── app/                 # orchestrateur et application Gradio
└── tests/                   # tests
```

Les classes EuroSAT sont définies **uniquement** dans `src/data/classes.py`, et tout prétraitement
d'image passe par `src/data/transforms.py`.

## Installation

Prérequis : Python 3.11 ou plus récent, Git.

```bash
git clone <url-du-dépôt>
cd <dossier-du-dépôt>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Vérifier l'installation :

```bash
ruff check .
pytest
```

### Ollama

1. Installer Ollama : https://ollama.com/download
2. Récupérer les modèles choisis dans `configs/default.yaml` (`rag.llm_model`, `rag.embedding_model`) :
   ```bash
   ollama pull qwen2.5:3b     # LLM, 1,9 Go
   ollama pull bge-m3         # embeddings, 1,2 Go
   ollama pull llama3.2:3b    # seulement pour refaire l'évaluation, 2 Go
   ```
3. Vérifier que le serveur répond : `ollama list`.

## Reproduire les expériences

Toutes les commandes se lancent depuis la racine du dépôt avec le venv activé.
La graine et les hyperparamètres sont lus dans `configs/default.yaml`.

| Étape | Commande |
|-------|----------|
| Télécharger les données | `python -m src.data.download` |
| Figer les splits (déjà versionnés dans `splits/`) | `python -m src.data.splits` |
| Entraîner la baseline (recherche sur la validation, écrit `models/baseline.joblib`) | `python -m src.baseline.train` |
| Ablation des blocs de descripteurs (validation) | `python -m src.baseline.train --ablation` |
| Évaluer la baseline sur la validation | `python -m src.baseline.evaluate --split val` |
| Évaluation **finale** de la baseline sur le test (une seule fois) | `python -m src.baseline.evaluate --split test --final` |
| Entraîner et évaluer le classifieur DL | `python -m src.dl.train` et `python -m src.dl.evaluate --split val` |
| Entraîner le modèle génératif (GAN conditionnel, `--resume` après interruption) | `python -m src.generative.train` |
| Évaluer les images générées avec les classifieurs (SVM + ResNet18) | `python -m src.generative.evaluate` |
| Générer des images à partir d'un texte | `python -m src.generative.generate "une forêt" --n 8` |
| Construire la base vectorielle du RAG (Ollama lancé, écrit `chroma_db/`) | `python -m src.rag.ingest` |
| Évaluer le RAG sur la grille (écrit `reports/metrics/rag.json` et le tableau à noter) | `python -m src.rag.evaluate` |
| Calculer les scores du RAG après la notation à la main | `python -m src.rag.evaluate --score` |

Détails, choix et résultats du modèle génératif : [`docs/generative.md`](docs/generative.md).

### Données, splits et prétraitement

- **Source** : EuroSAT RGB, 27 000 images Sentinel-2 de 64×64 pixels, 10 classes (2 000 à
  3 000 images par classe). `download.py` récupère l'archive sur le miroir Hugging Face
  `torchgeo/eurosat` (le serveur officiel du DFKI ne répond pas toujours) ; le contenu est celui
  de l'archive officielle. Les images sont extraites dans `data/2750/<classe>/` (ignoré par Git).
- **Splits** : 70 % train / 15 % val / 15 % test (18 900 / 4 050 / 4 050 images), **stratifiés
  par classe** (chaque classe est coupée séparément avec les mêmes proportions), graine `42`
  lue dans `configs/default.yaml`. Les fichiers `splits/{train,val,test}.csv` (colonnes
  `path,label`) sont versionnés : **ne pas les régénérer**, tout le monde doit utiliser les mêmes.
  Le test set ne sert qu'à l'évaluation finale.
- **Prétraitement** (`src/data/transforms.py`, à utiliser tel quel) : image PIL RGB → tenseur
  `float32` `(3, 64, 64)` avec `pixel / 255` puis `(x - 0.5) / 0.5`, donc valeurs dans
  `[-1, 1]` (compatible avec une sortie `tanh` de générateur ; `tensor_to_pil` est l'inverse
  exact). `get_eval_transform` est déterministe ; `get_train_transform` ajoute des
  retournements horizontaux/verticaux et des rotations de 90° aléatoires (tirés avec PyTorch :
  `torch.manual_seed` suffit à les reproduire). Une image non carrée (upload dans l'app) est
  redimensionnée en 64×64 **sans conserver le ratio** : elle est donc déformée.
- **Utilisation** :
  ```python
  from src.config import load_config
  from src.data.dataset import build_dataloaders

  loaders = build_dataloaders(load_config())  # {"train": ..., "val": ..., "test": ...}
  ```

### RAG

L'assistant répond aux questions à partir des documents de `knowledge_base/raw/` et cite ses sources.

1. **Ingestion** (`src/rag/ingest.py`) : les documents sont découpés en passages de 1 000 caractères
   qui gardent leurs titres, puis enregistrés dans Chroma avec les embeddings `bge-m3`. L'article
   EuroSAT est téléchargé pour un usage local et n'est pas versionné ; sans connexion, il est ignoré.
2. **Recherche** (`src/rag/retriever.py`) : les 3 passages les plus proches de la question, à laquelle
   on ajoute la classe prédite s'il y en a une. Sous une similarité de 0,40, la question est refusée
   sans appeler le LLM.
3. **Réponse** (`src/rag/chain.py`) : `qwen2.5:3b` répond en deux ou trois phrases et indique les
   passages utilisés. Une réponse sans passage valide devient un refus.

Relancer `python -m src.rag.ingest` après toute modification de `knowledge_base/raw/`. La base
`chroma_db/` n'est pas versionnée : sans elle, l'application ne peut pas charger le RAG.

**Évaluation** : 20 questions (`knowledge_base/rag_questions.json`), notées à la main.

| | qwen2.5:3b, 3 passages (retenu) | llama3.2:3b, 5 passages |
|---|---|---|
| Réponses justes / partielles / fausses | 11 / 5 / 4 | 11 / 5 / 4 |
| Bon passage retrouvé en entier (16 questions) | 12 | 14 |
| Refus corrects (4 questions sans réponse) | 3 | 2 |
| Refus à tort (16 questions) | 1 | 0 |
| Réponses avec une affirmation non étayée | 7 | 7 |
| Erreurs de recherche / du LLM | 1 / 3 | 0 / 4 |
| Latence médiane, sans GPU | 10,6 s | 15,4 s |

Définitions, limites et détail des réponses : `reports/metrics/rag.json`. Pour refaire l'évaluation,
déplacer d'abord `reports/metrics/rag_grading.csv`, qui contient les notes.

### Poids des modèles

Les poids ne sont pas versionnés dans Git. Lien de téléchargement (`dl_best.pt`, v1 ResNet18) : https://github.com/Abbasrx77/Advanced-DL-Project/releases/download/v1-dl/dl_best.pt . Placer le fichier dans `models/dl_best.pt`.

Baseline (`baseline.joblib`, SVM) : https://github.com/Abbasrx77/Advanced-DL-Project/releases/download/v1-baseline/baseline.joblib . Placer le fichier dans `models/baseline.joblib`.

Générateur (`generator.pt`, v1 GAN conditionnel) : https://github.com/Abbasrx77/Advanced-DL-Project/releases/download/v1-generative/generator.pt . Placer le fichier dans `models/generator.pt`.

## Lancer l'application

```bash
python -m src.app.app
```

## Licences et sources

- **EuroSAT** : « EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover
  Classification », IEEE JSTARS, 2019 (https://arxiv.org/abs/1709.00029).
  Licence : MIT (dépôt officiel https://github.com/phelber/EuroSAT) ; images issues de
  Sentinel-2 (programme Copernicus, accès libre).
- **Base de connaissances** : voir `knowledge_base/sources.md`.
- **Modèles pré-entraînés** : `torchvision` `ResNet18` (`ResNet18_Weights.DEFAULT`, poids pré-entraînés ImageNet, licence Apache-2.0).
- **Modèles du RAG** (téléchargés par Ollama, non redistribués dans ce dépôt) :
  - `bge-m3` (embeddings) : licence MIT (https://huggingface.co/BAAI/bge-m3).
  - `qwen2.5:3b` (LLM retenu) : Qwen Research License, usage **non commercial** uniquement
    (https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE).
  - `llama3.2:3b` (LLM comparé dans l'évaluation) : Llama 3.2 Community License
    (https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE).
