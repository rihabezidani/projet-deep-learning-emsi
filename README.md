# Projet Deep Learning — EMSI 2025–2026

## Vue d'ensemble

Projet de fin de module Deep Learning réalisé dans le cadre du cursus **EMSI 2025–2026**.
Il couvre les trois architectures fondamentales du Deep Learning supervisé à travers
trois notebooks Jupyter entièrement auto-contenus.

---

## Structure du projet

```
projet_dl_emsi/
├── Partie1_MLP_HeartDisease.ipynb      # MLP — données tabulaires
├── Partie2_CNN_FashionMNIST.ipynb      # CNN — vision par ordinateur
├── Partie3_RNN_Seq2Seq.ipynb           # RNN/LSTM/GRU + Seq2Seq
├── Partie4_Synthese_Transversale.ipynb # Synthèse comparative
└── README.md
```

---

## Datasets

| Partie | Dataset | Source | Format |
|--------|---------|--------|--------|
| I — MLP | **Heart Disease** (Cleveland, 303 individus, 13 variables) | GitHub mirror | CSV |
| II — CNN | **Fashion-MNIST** (70 000 images 28×28, 10 classes) | GitHub zalandoresearch | IDX binaire |
| III — Seq2Seq | **Corpus fra-eng** (2 000 paires générées) | Généré programmatiquement | Paires de chaînes |

Tous les téléchargements sont automatiques lors de l'exécution des notebooks.

---

## Résultats

| Partie | Modèle | Métrique principale | Résultat |
|--------|--------|---------------------|---------|
| I | MLP (128-64-32, Xavier, BatchNorm) | Accuracy test | **0.83** |
| I | — | F1-score (maladie) | **0.86** |
| II | CNN baseline (32-64, pad=1, max-pool) | Accuracy test | **0.897** |
| II | CNN plus filtres (64-128) | F1 macro | **0.893** |
| II | MLP image aplatie (référence) | Accuracy test | ~0.79 |
| III | RNN (modèle de langue) | Val loss | ~0.6 |
| III | LSTM (modèle de langue) | Val loss | ~0.5 |
| III | GRU (modèle de langue) | Val loss | ~0.5 |
| III | Seq2Seq GRU (greedy) | BLEU-4 | **0.953** |
| III | Seq2Seq GRU (beam=3) | BLEU-2 | **0.985** |

---

## Concepts couverts

### Partie I — MLP et Ingénierie PyTorch
- `nn.Module`, `named_parameters()`, `state_dict()`
- Propagation avant, rétropropagation, optimiseur Adam
- Deux implémentations : `nn.Sequential` et classe personnalisée
- Trois stratégies d'initialisation : Gaussienne, Constante, Xavier
- Sauvegarde / rechargement avec vérification `torch.allclose`
- Métriques : accuracy, précision, rappel, F1, matrice de confusion

### Partie II — CNN et Vision
- Corrélation croisée 2D, max-pool, avg-pool — implémentations maison vs PyTorch
- Formule dimensionnelle $H_{out} = \lfloor (H+2P-K)/S \rfloor + 1$ (vérifiée)
- `ConvBlock` + `CNN` entièrement paramétrés via `CONFIG`
- 4 ablations architecturales : baseline, sans padding, avg-pooling, plus filtres
- Hooks PyTorch pour la visualisation des cartes de caractéristiques
- Comparaison MLP vs CNN sur les mêmes données

### Partie III — RNN, LSTM, GRU et Seq2Seq
- Portes LSTM (oubli, entrée, sortie) et leur rôle contre le vanishing gradient
- Portes GRU (réinitialisation, mise à jour)
- Corpus fra-eng : `Vocab`, tokenisation, encodage PAD/BOS/EOS/UNK
- `LMModel` paramétré (RNN / LSTM / GRU) avec masked cross-entropy
- `Encoder` + `Decoder` + `Seq2Seq` avec teacher forcing configurable
- `greedy_decode()` et `beam_decode()` (log-probs, normalisation par longueur)
- `bleu_score()` réimplémenté (n-grammes jusqu'à BLEU-4 + pénalité de brièveté)

### Partie IV — Synthèse Transversale
- Tableau comparatif MLP / CNN / RNN selon : biais inductif, type de données, paramètres
- Analyse de la relation biais inductif ↔ structure des données
- Ingénierie PyTorch commune (`nn.Module`, `state_dict`, boucle d'entraînement)
- Perspectives : attention de Bahdanau, Transformers, LLM

---

## Dépendances

```
torch>=2.0
torchvision>=0.15
numpy
pandas
matplotlib
seaborn
scikit-learn
```

Installation :
```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn
```

---

## Exécution

Chaque notebook est **indépendant** — il peut être exécuté seul, dans l'ordre 1→4 ou en désordre.
Les données sont téléchargées automatiquement à la première exécution et mises en cache localement.

```bash
jupyter notebook Partie1_MLP_HeartDisease.ipynb
jupyter notebook Partie2_CNN_FashionMNIST.ipynb
jupyter notebook Partie3_RNN_Seq2Seq.ipynb
jupyter notebook Partie4_Synthese_Transversale.ipynb
```

---

## Principes de conception

- **Aucune valeur hard-codée** : tous les hyperparamètres passent par la `@dataclass Config`.
- **Auto-contenu** : téléchargement, préparation, modèle, évaluation dans un seul fichier.
- **Reproductible** : `set_seed(42)` en tête de chaque notebook.
- **Pédagogique** : implémentations maison + PyTorch vérifiées par `allclose`.

---

*EMSI 2025–2026 — Module Deep Learning*
