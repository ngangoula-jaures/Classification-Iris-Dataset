# Apprentissage Supervisé : Classification sur Iris Dataset

Ce projet consiste à implémenter, optimiser et comparer plusieurs modèles d'apprentissage supervisé pour résoudre un problème de classification multi-classe à l'aide du jeu de données classique **Iris**.

---

## 📋 Table des Matières
1. [Description du Projet](#description-du-projet)
2. [Structure du Projet](#structure-du-projet)
3. [Installation et Prérequis](#installation-et-prérequis)
4. [Préparation et Prétraitement des Données](#préparation-et-prétraitement-des-données)
5. [Modèles Entraînés et Résultats](#modèles-entraînés-et-résultats)
    - [1. k-Nearest Neighbors (k-NN)](#1-k-nearest-neighbors-k-nn)
    - [2. Support Vector Classification Linéaire (LinearSVC)](#2-support-vector-classification-linéaire-linearsvc)
    - [3. Arbre de Décision (Decision Tree)](#3-arbre-de-décision-decision-tree)
6. [Visualisation de l'Arbre de Décision](#visualisation-de-larbre-de-décision)

---

## 📝 Description du Projet
Le but de ce projet est de prédire la variété d'une fleur d'Iris (Setosa, Versicolor ou Virginica) en se basant uniquement sur la longueur et la largeur de ses pétales.

Nous comparons trois algorithmes classiques :
* **k-NN (k-Nearest Neighbors)** : Un algorithme basé sur la proximité des voisins, optimisé par recherche sur grille.
* **LinearSVC** : Une machine à vecteurs de support avec un noyau linéaire.
* **Arbre de décision** : Un modèle d'arbre dont la profondeur maximale a été optimisée et qui est entièrement visualisable.

---

## 📁 Structure du Projet
Le dépôt contient les fichiers suivants :
* **[day02_ml.ipynb](file:///Ubuntu/home/jaures/C-DAT-600-ABJ-2-2-ml02-16/day02_ml.ipynb)** : Notebook Jupyter contenant l'ensemble du pipeline de données (analyse, entraînement, recherche d'hyperparamètres et tracés graphiques des frontières de décision).
* **[iris_dataset.csv](file:///Ubuntu/home/jaures/C-DAT-600-ABJ-2-2-ml02-16/iris_dataset.csv)** : Jeu de données Iris extrait avec 3 colonnes principales : `petal_length`, `petal_width` et `species`.
* **[iris_decision_tree.png](file:///Ubuntu/home/jaures/C-DAT-600-ABJ-2-2-ml02-16/iris_decision_tree.png)** : Représentation graphique de l'arbre de décision optimal généré et exporté par le code.

---

## 🛠️ Installation et Prérequis
### Dépendances Python
Pour exécuter le notebook, assurez-vous d'avoir les bibliothèques suivantes installées :
```bash
pip install pandas numpy scikit-learn matplotlib seaborn pydotplus
```

### Outil Système Optionnel
Pour que la génération de l'arbre de décision fonctionne avec la bibliothèque `pydotplus`, vous devez avoir installé l'utilitaire système **Graphviz** sur votre machine et l'avoir ajouté à vos variables d'environnement (`PATH`).

---

## ⚙️ Préparation et Prétraitement des Données
Le notebook charge le fichier `iris_dataset.csv` et applique les étapes de préparation suivantes :
1. **Encodage de la Variable Cible** (`species`) :
   * `Iris-setosa` ➔ **`0`**
   * `Iris-versicolor` ➔ **`1`**
   * `Iris-virginica` ➔ **`2`**
2. **Sélection des Caractéristiques** : Utilisation exclusive de la longueur des pétales (`petal_length`) et de la largeur des pétales (`petal_width`) comme variables explicatives ($X$).
3. **Partitionnement du Dataset** : Division en jeu d'entraînement (70 %) et jeu de test (30 %) avec un `random_state=42` pour garantir la reproductibilité des résultats.

---

## 🤖 Modèles Entraînés et Résultats

### 1. k-Nearest Neighbors (k-NN)
* **Recherche d'Hyperparamètres** : Optimisation du nombre de voisins `n_neighbors` de 1 à 29 via `GridSearchCV` avec une validation croisée à 5 plis (`cv=5`).
* **Résultat Optimal** : `n_neighbors = 6` (Score de précision moyen en validation croisée : **96%**).
* **Performance sur le Jeu de Test** :
  * **Exactitude (Accuracy)** : **100%** (1.00)
  * **Rappel par classe (Recall)** : `[1.0, 1.0, 1.0]` (Toutes les fleurs du jeu de test ont été classées correctement).
  * **Matrice de Confusion** :
    ```python
    [[19  0  0]
     [ 0 13  0]
     [ 0  0 13]]
    ```

### 2. Support Vector Classification Linéaire (LinearSVC)
* **Modèle** : `LinearSVC` entraîné avec les paramètres par défaut.
* **Performance sur le Jeu de Test** :
  * **Exactitude (Accuracy)** : **96%** (0.96)

### 3. Arbre de Décision (Decision Tree)
* **Recherche d'Hyperparamètres** : Optimisation de la profondeur maximale `max_depth` (de 1 à 5) via `GridSearchCV` avec une validation croisée à 5 plis (`cv=5`).
* **Résultat Optimal** : `max_depth = 3` (Score de précision moyen en validation croisée : **93%**).
* **Performance sur le Jeu de Test** :
  * **Exactitude (Accuracy)** : **96%** (0.96)

---

## 📊 Visualisation de l'Arbre de Décision
Le modèle d'arbre de décision optimisé (`max_depth = 3`) a été exporté sous forme d'image PNG :
![Iris Decision Tree](file:///Ubuntu/home/jaures/C-DAT-600-ABJ-2-2-ml02-16/iris_decision_tree.png)

### Interprétation de l'Arbre
* Le premier nœud racine utilise le critère `petal_length <= 2.45` pour isoler parfaitement la classe **Setosa** (classe 0).
* Les nœuds suivants affinent la séparation entre **Versicolor** (classe 1) et **Virginica** (classe 2) en utilisant des seuils sur `petal_width` (ex: `petal_width <= 1.75`) et à nouveau `petal_length` (ex: `petal_length <= 4.75`).
