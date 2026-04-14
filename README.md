# 🎭 Text Classification with XLNet — Fine-Tuning for Emotion Detection

Fine-tuning du modèle **XLNet** pour la classification d'émotions à partir de tweets.
Le notebook couvre un pipeline complet : du prétraitement des données jusqu'à l'inférence avec un modèle personnalisé.

---

## 📋 Table des matières

- [Aperçu du projet](#aperçu-du-projet)
- [Structure du notebook](#structure-du-notebook)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Structure des données](#structure-des-données)
- [Utilisation](#utilisation)
- [Concepts clés](#concepts-clés)
- [Modèle utilisé](#modèle-utilisé)
- [Stack technique](#stack-technique)

---

## Aperçu du projet

Ce projet fine-tune le modèle `xlnet-base-cased` pour reconnaître automatiquement l'émotion exprimée dans un texte court. Le modèle apprend à classer chaque texte dans l'une des 4 catégories :

| Label | Émotion | Entier |
|-------|---------|--------|
| `anger`   | Colère  | 0 |
| `fear`    | Peur    | 1 |
| `joy`     | Joie    | 2 |
| `sadness` | Tristesse | 3 |

### Pipeline global

```
Données brutes (CSV)
    │
    ▼
1. Preprocessing      — nettoyage emojis & mentions @, équilibrage des classes
    │
    ▼
2. Tokenisation       — XLNetTokenizer, padding gauche, max_length=128
    │
    ▼
3. Fine-tuning        — XLNetForSequenceClassification + HuggingFace Trainer
    │
    ▼
4. Évaluation         — accuracy par epoch via compute_metrics()
    │
    ▼
5. Inférence          — pipeline('text-classification') sur modèle fine-tuné
```

---

## Structure du notebook

```
Text_classification_with_XLNET.ipynb
│
├── 1. Prétraitement des données
│      ├── 1.1 Nettoyage du texte      — suppression emojis (cleantext) + mentions (regex)
│      ├── 1.2 Équilibrage des classes — sous-échantillonnage au minimum de chaque classe
│      └── 1.3 Encodage & splits       — LabelEncoder, train/val/test, DatasetDict
│
├── 2. Tokenisation avec XLNetTokenizer
│      ├── tokenize_function()          — padding='max_length', max_length=128, truncation=True
│      └── Exploration des embeddings  — input_ids, attention_mask, token_type_ids
│
├── 3. Fine-tuning du modèle XLNet
│      ├── XLNetForSequenceClassification.from_pretrained()
│      ├── compute_metrics()            — accuracy via evaluate.load('accuracy')
│      ├── TrainingArguments            — output_dir, eval_strategy, num_train_epochs
│      ├── Trainer                      — train_dataset, eval_dataset, compute_metrics
│      └── trainer.train()              — boucle d'entraînement avec eval par epoch
│
├── 4. Évaluation
│      └── trainer.evaluate()           — eval_loss, eval_accuracy
│
└── 5. Sauvegarde, rechargement & inférence
       ├── model.save_pretrained()
       ├── XLNetForSequenceClassification.from_pretrained()
       ├── pipeline('text-classification')
       └── clf(text, top_k=None)        — scores pour toutes les classes
```

---

## Prérequis

- Python **3.11**
- Conda (recommandé)
- GPU optionnel (le notebook tourne sur CPU avec un petit sous-ensemble)
- Connexion internet pour le premier téléchargement du modèle XLNet (~467 Mo)

---

## Installation

### 1. Créer et activer l'environnement Conda

```bash
conda create --name llms_course_env python=3.11
conda activate llms_course_env
```

### 2. Installer les dépendances

```bash
pip install transformers torch datasets evaluate scikit-learn pandas clean-text
```

### 3. Installer Jupyter et enregistrer le kernel

```bash
pip install ipykernel jupyterlab notebook
python -m ipykernel install --user --name=llms_course_env
```

---

## Structure des données

Les fichiers CSV doivent être placés dans un dossier `emotions_data/` :

```
emotions_data/
├── emotion-labels-train.csv   # 3 613 exemples
├── emotion-labels-test.csv    # 3 142 exemples
└── emotion-labels-val.csv     # 347 exemples
```

Format attendu (2 colonnes) :

| text | label |
|------|-------|
| Just got back from seeing... | joy |
| I feel like I am drowning... | fear |

---

## Utilisation

Ouvrez le notebook dans Jupyter, sélectionnez le kernel `llms_course_env` et exécutez les cellules dans l'ordre.

> **Note** : L'entraînement utilise un sous-ensemble de 100 exemples pour la démonstration. Pour des performances réelles, retirez la ligne `select(range(100))` et utilisez le dataset complet.

---

## Concepts clés

### Fine-tuning vs. pré-entraînement

Le **pré-entraînement** apprend des représentations générales sur de grands corpus (milliards de tokens). Le **fine-tuning** adapte ces représentations à une tâche spécifique sur un petit dataset étiqueté. On ne repart pas de zéro : les poids pré-entraînés sont une excellente initialisation.

```
XLNet pré-entraîné (généraliste)
    │
    ▼  Ajout d'une tête de classification (4 neurones)
    │
    ▼  Entraînement sur les données d'émotions
    │
    ▼  XLNet fine-tuné (spécialisé en détection d'émotions)
```

### Équilibrage des classes

Le dataset original est **déséquilibré** : `fear` (2 252 exemples) contre `sadness` (1 533). Un modèle entraîné sans équilibrage apprend à sur-classifier les classes majoritaires. La solution utilisée ici est le **sous-échantillonnage** : on réduit toutes les classes à la taille de la plus petite.

```python
g = data.groupby('label')
# Sous-échantillonnage au minimum de chaque classe (1533 exemples par label)
data = pd.DataFrame(g.apply(lambda x: x.sample(g.size().min()).reset_index(drop=True)))
```

### Tokenisation XLNet et tokens spéciaux

XLNet utilise **SentencePiece** et place ses tokens spéciaux **à la fin** (contrairement à BERT) :

```
[<pad>...<pad>] [texte tokenisé] [<sep>] [<cls>]
     gauche                        fin     fin
```

| Token | ID | Rôle | token_type_ids |
|-------|----|------|----------------|
| `<pad>` | 5 | Rembourrage (ignoré par le modèle) | 3 |
| Tokens texte | variable | Contenu réel | 0 |
| `</s>` (sep) | 2 | Fin de séquence | 0 |
| `<cls>` | 3 | Classification (représentation globale) | 2 |

### Le HuggingFace Trainer

Le `Trainer` abstrait toute la boucle d'entraînement :

```python
training_args = TrainingArguments(
    output_dir="test_trainer",
    eval_strategy="epoch",      # Évalue l'accuracy à chaque epoch
    num_train_epochs=3
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=small_train_dataset,
    eval_dataset=small_eval_dataset,
    compute_metrics=compute_metrics    # Appelé automatiquement après chaque epoch
)

trainer.train()
```

### Inférence avec `top_k=None`

```python
clf = pipeline("text-classification", fine_tuned_model, tokenizer=tokenizer)

# top_k=None retourne les scores pour TOUTES les classes
clf("I feel so happy today!", top_k=None)
# → [{'label': 'joy', 'score': 0.89}, {'label': 'anger', 'score': 0.04}, ...]
```

---

## Modèle utilisé

| Modèle | Architecture | Paramètres | Entraîné sur |
|--------|-------------|-----------|--------------|
| `xlnet-base-cased` | XLNet (Permutation LM) | 117M | BooksCorpus + Wikipedia (anglais) |

**Pourquoi XLNet ?** XLNet améliore BERT sur plusieurs points :
- Modélisation **autorégressive** avec permutations → capture les dépendances bidirectionnelles sans masquage
- Préserve la **casse** (adapté aux tweets)
- **SentencePiece** : meilleure gestion des mots rares et des hashtags

---

## Stack technique

| Composant | Technologie |
|-----------|-------------|
| Modèle de base | `xlnet-base-cased` (HuggingFace Hub) |
| Fine-tuning | HuggingFace Transformers — `Trainer` + `TrainingArguments` |
| Tokenisation | `XLNetTokenizer` (SentencePiece) |
| Dataset | HuggingFace `datasets` — `DatasetDict` |
| Évaluation | HuggingFace `evaluate` — accuracy |
| Nettoyage texte | `cleantext` + `re` |
| Encodage labels | `sklearn.preprocessing.LabelEncoder` |
| Inférence | HuggingFace `pipeline('text-classification')` |
| Environnement | Python 3.11 · Conda · Jupyter |
