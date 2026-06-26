# Mini Réseau de Neurones NumPy à partir de Zéro (Problème XOR)

Ce projet implémente un réseau de neurones multicouche complet à partir de zéro, en utilisant uniquement **NumPy** pour l'algèbre linéaire et **Matplotlib** pour les visualisations graphiques. Le réseau est entraîné pour résoudre le problème classique du **XOR (OU Exclusif)** sur des données propres puis sur un jeu de données bruité pour évaluer sa robustesse.

---

## 1. Arborescence du Projet

Voici la structure complète des fichiers du projet :

```
Project_Python4AI/
├── TP_reseau_neurones.py           # Script principal contenant l'implémentation complète
├── TP_NumPy_Matplotlib_Fonction_Activation_Mini_Reseau_Neurone_XOR.md  # Sujet original du TP (Notebook exporté)
├── explication_tp.md                # Explication détaillée du projet (en Français)
├── README.md                       # Fiche de présentation pour GitHub (ce fichier)
└── [Images de visualisation]
    ├── etape4_comparatif.png       # Comparaison des 5 premières fonctions d'activation
    ├── etape5_subplots_2x2.png     # Grille 2x2 des fonctions majeures
    ├── etape6_comparatif_6.png     # Comparaison avec Softplus et ELU
    ├── etape6_subplots_dynamic.png # Grille 3x2 dynamique de toutes les activations
    ├── etape7_xor_dataset.png      # Tracé des points du dataset XOR de base
    ├── etape14_convergence.png     # Courbe de convergence de la perte (MSE)
    ├── etape15_confusion_matrix.png# Matrice de confusion sur le dataset bruité
    └── etape16_roc_curve.png        # Courbe ROC et score AUC
```

---

## 2. Architecture du Réseau de Neurones

Le modèle implémente une architecture de type **2 → 3 → 1** :
*   **Couche d'entrée (2 neurones)** : Reçoit les coordonnées $(x_1, x_2)$.
*   **Couche cachée (3 neurones)** : Effectue une transformation non-linéaire à l'aide de la fonction d'activation tangente hyperbolique (`Tanh`).
*   **Couche de sortie (1 neurone)** : Produit la probabilité $\hat{y}$ d'appartenance à la classe 1 via une fonction `Sigmoid`.

---

## 3. Étapes Réalisées

### Partie A : Fonctions d'Activation & Réseau XOR Standard

1.  **Fonctions d'activation & dérivées (Étapes 1 à 6)** :
    *   Implémentation de `ReLU`, `Sigmoid`, `Sigmoid_stable` (évite les overflows), `Tanh`, `Leaky ReLU`, `Softplus` et `ELU`.
    *   Définition de leurs dérivées respectives pour la rétropropagation.
    *   Génération de graphiques comparatifs individuels et collectifs pour chaque fonction.
2.  **Dataset XOR de base (Étape 7)** :
    *   Définition des 4 points logiques du XOR et de leurs classes.
    *   Visualisation sur un repère 2D (croix violettes pour la classe 0, cercles jaunes pour la classe 1).
3.  **Initialisation & Forward Pass (Étapes 8 à 10)** :
    *   Initialisation déterministe avec la graine aléatoire 42 pour reproduire les résultats attendus.
    *   Implémentation de la propagation avant (`forward`).
4.  **Calcul de la perte & Rétropropagation (Étapes 11 & 12)** :
    *   Calcul de l'erreur quadratique moyenne (MSE) : perte initiale = **0.252173**.
    *   Implémentation des gradients analytiques (`backward`) à l'aide de la règle de dérivation en chaîne (Chain Rule).
5.  **Entraînement & Convergence (Étapes 13 & 14)** :
    *   Entraînement sur 4000 époques avec un pas d'apprentissage de `lr=0.8`.
    *   Génération de la courbe de convergence de la perte (MSE).
    *   *Note sur l'échelle* : La perte décroît rapidement de 0.25 à près de 0.0002. L'axe Y de convergence du sujet est focalisé sur la fin (`0.00015` à `0.00055`) pour analyser la phase terminale d'ajustement.

---

### Partie B : Dataset XOR Bruité & Évaluation du Modèle

Cette partie simule un cas de classification supervisée réel en introduisant du bruit sur les données.

1.  **Génération & Séparation (Étapes B.1 & B.2)** :
    *   Duplication des points XOR 100 fois pour obtenir 400 exemples.
    *   Ajout d'un bruit gaussien $\mathcal{N}(0, 0.05)$ sur les caractéristiques.
    *   Inversion de 4% des étiquettes (flip de labels) pour simuler des erreurs de mesure.
    *   Séparation en ensembles d'entraînement (80% soit 320 échantillons) et de test (20% soit 80 échantillons).
2.  **Entraînement Robuste (Étape B.3)** :
    *   Entraînement sur le dataset bruité pendant 100 000 époques (`lr=0.5`).
3.  **Matrice de Confusion (Étapes B.4 & B.5)** :
    *   Calcul et tracé de la matrice de confusion.
    *   **Résultats obtenus** :
        *   **Vrais Positifs (TP)** : 32
        *   **Vrais Négatifs (TN)** : 43
        *   **Faux Positifs (FP)** : 3
        *   **Faux Négatifs (FN)** : 2
4.  **Métriques de classification (Étape B.6)** :
    *   **Exactitude (Accuracy)** : `0.9375` (93.75%)
    *   **Précision** : `0.9143`
    *   **Rappel (Recall)** : `0.9412`
    *   **F1-Score** : `0.9275`
5.  **Courbe ROC & Aire sous la courbe (AUC) (Étape B.7)** :
    *   Calcul des taux de vrais positifs et faux positifs pour 200 seuils différents.
    *   Calcul de l'aire sous la courbe (AUC) par intégration trapézoïdale : **`AUC = 0.9335`**.
    *   *Note sur l'AUC* : L'AUC de `0.8880` mentionnée en fin de sujet correspond à un modèle entraîné sur seulement 1000 époques au lieu de 100 000 époques (le modèle continue d'affiner ses probabilités avec plus d'époques, améliorant l'AUC globale sans changer la classification brute au seuil de 0.5).

---

## 4. Pré-requis et Exécution

Pour faire tourner le script, vous devez installer les bibliothèques scientifiques standards de Python :

```bash
pip install numpy matplotlib scipy
```

Pour exécuter le script principal et générer l'intégralité des graphiques :

```bash
python TP_reseau_neurones.py
```
