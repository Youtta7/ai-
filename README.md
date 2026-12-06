# Sujet 17 – Analyse Automatique du Sentiment des Réclamations

## 1. Description du Projet

Ce projet consiste à développer une solution d'Intelligence Artificielle capable d'analyser automatiquement des réclamations clients afin d'identifier le sentiment exprimé (**Positif**, **Négatif** ou **Neutre**) et de dégager les **tendances globales** (statistiques et graphiques) pour faciliter la prise de décision[cite: 1].

## 2. Fonctionnalités Clés _(Ce que fait l'application)_

**Prétraitement NLP :** Nettoyage et normalisation automatique des textes des réclamations avant l'analyse.
**Classification automatique :** Prédiction du sentiment (_Positif_, _Négatif_, _Neutre_) accompagnée d'un score de confiance grâce à un modèle préentraîné[cite: 1].
**Analyse des tendances globales :** Calcul des pourcentages par catégorie de sentiment et génération de graphiques (histogrammes)
**Interface interactive :** Application web permettant de tester une réclamation en temps réel ou d'importer un fichier de données.

## 3. Travail réalisé

- Constitution et étiquetage du dataset `data/reclamations.csv`.
- Module de prétraitement `src/preprocessing.py` (spaCy).
- Pipeline TF-IDF + Régression Logistique, entraînement, évaluation et sauvegarde dans `src/model.py`.
- Application Streamlit `app.py` (saisie de texte, import CSV, statistiques et graphiques).
- Mise en place d'un environnement virtuel `.venv`, d'un `requirements.txt` et du dépôt Git.

## 4. Technologies Utilisées _(Les outils techniques)_

**Langage :** Python 3.x
**NLP & Machine Learning :** spacy, scikit-learn (TF-IDF + Régression Logistique)
**Sauvegarde du modèle :** joblib
**Traitement de données & Visualisation :** `pandas`, `numpy`, `matplotlib`
**Interface Web :** `streamlit`

## 5. Partie Intelligence Artificielle

### 5.1 Algorithme / modèle utilisé

Pipeline scikit-learn : **TF-IDF** (unigrammes + bigrammes) puis **Régression Logistique** multiclasse (`C = 2.0`, `class_weight='balanced'`).
Pour chaque classe, le modèle calcule un score `S = Σ w × x + b` à partir des poids TF-IDF, puis applique **Softmax** pour obtenir une probabilité par classe. La classe la plus probable est retournée et sa probabilité sert de **score de confiance**.

**Pourquoi pas un transformer ?** Dataset de taille limitée (moins de surapprentissage), entraînement en quelques secondes sans GPU, forte interprétabilité (on voit les mots qui influencent la décision) et déploiement simple avec un fichier `.pkl`.

### 5.2 Dataset et source

Fichier `data/reclamations.csv` : réclamations clients en français, étiquetées manuellement en 3 classes (Positif, Neutre, Négatif). Dataset constitué par le groupe pour ce mini-projet.

### 5.3 Taille et répartition des données

| Ensemble            | Taille | Détail                                                               |
| ------------------- | ------ | -------------------------------------------------------------------- |
| Dataset complet     | 155    | Positif : 53 (34,2 %) · Neutre : 48 (31,0 %) · Négatif : 54 (34,8 %) |
| Entraînement (80 %) | 124    | Apprentissage des poids `w` et du biais `b`                          |
| Test (20 %)         | 31     | Neutre : 10 · Négatif : 11 · Positif : 10                            |

### 5.4 Prétraitement

Réalisé avec spaCy dans `preprocessing.py` :

1. mise en minuscules et découpage en tokens ;
2. suppression des stop words (« le », « est », « je », « très »…) ;
3. suppression de la ponctuation ;
4. lemmatisation (« arrivé » → « arriver ») en **conservant les négations** (« pas », « ne », « jamais ») pour ne pas perdre le sens négatif.

```python
tokeniser("Le colis n'est pas arrivé, je suis très déçu !")
# ['colis', 'pas', 'arriver', 'déçu']
```

### 5.5 Méthode d'entraînement

Le texte prétraité est vectorisé avec TF-IDF (chaque mot reçoit un poids d'autant plus élevé qu'il est rare : `IDF(t) = ln(N / n_t)`). La régression logistique est entraînée sur les 124 réclamations d'entraînement en minimisant la perte logarithmique. Le pipeline (vectoriseur + modèle) est ensuite sauvegardé avec joblib dans `models/sentiment_model.pkl`.

### 5.6 Protocole de test

Séparation 80 % entraînement / 20 % test (31 réclamations jamais vues pendant l'apprentissage). Les performances sont mesurées uniquement sur le jeu de test.

### 5.7 Métriques d'évaluation

Accuracy, précision, rappel, F1-score par classe et matrice de confusion.

### 5.8 Limites

- **Corpus restreint** (155 réclamations, 31 en test) : résultats peu stables.
- **Surapprentissage** : 100 % de précision en entraînement contre 61,3 % en test.
- **Pas de compréhension du contexte** : « très beau colis », clairement positif, est classé Neutre (40 %) avec des probabilités presque égales entre les 3 classes (~33 %), car le dataset manque d'expressions positives variées.
- **Classe Neutre** difficile à séparer des deux autres (rappel de 0,40).
- Le graphique « par période » utilise des périodes **fictives** (démonstration).
- **Perspectives :** élargir le dataset et passer à un modèle contextuel (CamemBERT).

## 6. Résultats obtenus : captures d'écran et exemples d'exécution

**Évaluation du modèle (terminal)**

![Évaluation](images/evaluation_terminal.png)

**Matrice de confusion**

![Matrice de confusion](images/matrice_confusion.png)

**Interface Streamlit**

![Interface](images/interface_streamlit.png)

**Statistiques du dataset (155 réclamations)**

![Statistiques](images/stats_dataset.png)

**Répartition par catégorie et par période (dataset)**

![Graphiques dataset](images/graphiques_dataset.png)

**Prédictions avec score de confiance**

![Prédictions](images/predictions.png)

**Répartition pour les réclamations saisies**

![Graphiques prédictions](images/graphiques_predictions.png)

## 7. Difficultés rencontrées et solutions apportées

| Difficulté                                                                      | Solution                                            |
| ------------------------------------------------------------------------------- | --------------------------------------------------- |
| Les négations (« pas », « ne », « jamais ») étaient supprimées comme stop words | Liste de négations conservées dans le prétraitement |
| Formes variées d'un même mot (« arrivé », « arrivée »…)                         | Lemmatisation avec spaCy                            |
| Expressions positives mal reconnues (« très beau colis »)                       | Cas analysé comme limite ; piste : plus de données  |
| Rechargement lent du modèle                                                     | Sauvegarde du pipeline avec joblib                  |
| Conflits de versions de bibliothèques                                           | Environnement virtuel `.venv` et `requirements.txt` |

## 8. Répartition du travail entre les membres du groupe

Le travail a été réalisé **en binôme** : chaque étape du projet a été menée conjointement par **Ouertatani Eya** et **Sai Roua**, sans répartition séparée des tâches.

| Étape               | Travail réalisé                                                                    | Membres              |
| ------------------- | ---------------------------------------------------------------------------------- | -------------------- |
| 1. Analyse du sujet | Compréhension de l'objectif, de la problématique et des fonctionnalités attendues  | Eya et Roua ensemble |
| 2. Dataset          | Constitution et étiquetage des 155 réclamations (`reclamations.csv`)               | Eya et Roua ensemble |
| 3. Prétraitement    | Nettoyage, tokenisation, lemmatisation, gestion des négations (`preprocessing.py`) | Eya et Roua ensemble |
| 4. Modèle IA        | Pipeline TF-IDF + Régression Logistique, entraînement, sauvegarde (`model.py`)     | Eya et Roua ensemble |
| 5. Évaluation       | Accuracy, rapport de classification, matrice de confusion, analyse des limites     | Eya et Roua ensemble |
| 6. Interface        | Application Streamlit : saisie, import CSV, graphiques (`app.py`)                  | Eya et Roua ensemble |
| 7. Tests            | Essais sur de nouvelles réclamations et validation de l'application                | Eya et Roua ensemble |
| 8. Documentation    | README, captures d'écran, présentation                                             | Eya et Roua ensemble |

## 9. Auteurs

**ouertatani eya**

**sai roua**
