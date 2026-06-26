"""
=============================================================================
TP - Implémentation d'un Mini Réseau de Neurones avec NumPy
=============================================================================
Objectif :
    Concevoir, implémenter et analyser un réseau de neurones multicouche
    à partir de zéro en utilisant uniquement NumPy et Matplotlib.

Structure :
    Partie A : Fonctions d'activation + Mini réseau XOR
    Partie B : Dataset bruité + Évaluation complète du modèle
=============================================================================
"""

# =============================================================================
# ÉTAPE 1 — Imports & Création du vecteur x
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt

# Vecteur x : 600 points régulièrement espacés entre -3 et 3
# Utilisé pour tracer les fonctions d'activation
x = np.linspace(-3, 3, 600)

print("=" * 60)
print("ÉTAPE 1 — Imports & Dataset OK")
print(f"  x.shape = {x.shape}  |  x[0] = {x[0]:.2f}  |  x[-1] = {x[-1]:.2f}")
print("=" * 60)


# =============================================================================
# ÉTAPE 2 — Fonctions d'Activation & leurs Dérivées
# =============================================================================
# Chaque fonction est définie séparément puis stockée dans un dictionnaire
# pour pouvoir être sélectionnée dynamiquement lors de l'entraînement.

# --- 2.1 Définition des fonctions d'activation ---

def relu(z):
    """ReLU : f(x) = max(0, x)"""
    return np.maximum(0, z)

def sigmoid(z):
    """Sigmoid standard : f(x) = 1 / (1 + e^-x)"""
    return 1 / (1 + np.exp(-z))

def sigmoid_stable(z):
    """
    Sigmoid numériquement stable — évite l'overflow/underflow.
    Pour x > 0 : 1 / (1 + e^-x)
    Pour x <= 0 : e^x / (1 + e^x)
    """
    out = np.where(
        z >= 0,
        1 / (1 + np.exp(-z)),
        np.exp(z) / (1 + np.exp(z))
    )
    return out

def tanh_act(z):
    """Tanh : f(x) = tanh(x)"""
    return np.tanh(z)

def leaky_relu(z, alpha=0.1):
    """Leaky ReLU : f(x) = x si x>0, sinon alpha*x"""
    return np.where(z > 0, z, alpha * z)

# --- 2.2 Définition des dérivées ---
# Convention du .md : chaque dérivée reçoit soit z (pré-activation)
# soit out (post-activation, déjà calculée en forward) pour plus d'efficacité.

def d_relu(z):
    """Dérivée de ReLU par rapport à z"""
    return (z > 0).astype(float)

def d_sigmoid(out):
    """Dérivée de Sigmoid en fonction de la sortie : s*(1-s)"""
    return out * (1 - out)

def d_sigmoid_stable(out):
    """Dérivée de Sigmoid_stable en fonction de la sortie : s*(1-s)"""
    return out * (1 - out)

def d_tanh(out):
    """Dérivée de Tanh en fonction de la sortie : 1 - a²"""
    return 1 - out ** 2

def d_leaky_relu(z, alpha=0.1):
    """Dérivée de Leaky ReLU par rapport à z"""
    return np.where(z > 0, 1.0, alpha)

# --- 2.3 Dictionnaire des fonctions d'activation ---
# Clé : nom de la fonction | Valeur : la fonction callable
activations = {
    "Relu":           relu,
    "Sigmoid":        sigmoid,
    "Sigmoid_stable": sigmoid_stable,
    "Tanh":           tanh_act,
    "LeakyRelu":      leaky_relu,
}

# --- 2.4 Dictionnaire des dérivées ---
# Tuple : (type_d_argument, fonction_derivee)
# "z"   -> la dérivée prend la pré-activation z  en entrée
# "out" -> la dérivée prend la post-activation a en entrée (plus efficace)
d_activations = {
    "Relu":           ("z",   d_relu),
    "Sigmoid":        ("out", d_sigmoid),        # y_hat = sigmoid(z)
    "Sigmoid_stable": ("out", d_sigmoid_stable), # y_hat = sigmoid_stable(z)
    "Tanh":           ("out", d_tanh),            # a = tanh(z)
    "LeakyRelu":      ("z",   d_leaky_relu),
}

print("=" * 60)
print("ÉTAPE 2 — Fonctions d'activation & dérivées OK")
for name, fn in activations.items():
    print(f"  {name:16s} -> f(0) = {fn(np.array([0.0]))[0]:.4f}")
print("=" * 60)


# =============================================================================
# ÉTAPE 3 — Dictionnaires Couleurs & Marqueurs
# =============================================================================
# Une couleur distincte et un marqueur distinct par courbe d'activation.
# Codes couleurs disponibles : tab:blue/orange/green/red/purple/brown/pink/gray/olive/cyan
# Codes marqueurs disponibles : "o"=cercle, "s"=carré, "^"=triangle haut,
#                               "v"=triangle bas, "D"=losange, "x"=croix, "*"=étoile

couleurs = {
    "Relu":           "tab:blue",
    "Sigmoid":        "tab:green",
    "Sigmoid_stable": "tab:purple",
    "Tanh":           "tab:red",
    "LeakyRelu":      "tab:orange",
}

markers = {
    "Relu":           "o",   # cercle (circle)
    "Sigmoid":        "^",   # triangle haut (triangle-up)
    "Sigmoid_stable": "D",   # losange (diamond)
    "Tanh":           "v",   # triangle bas (triangle-down)
    "LeakyRelu":      "s",   # carré (square)
}

print("=" * 60)
print("ETAPE 3 — Couleurs & Marqueurs OK")
for name in couleurs:
    print(f"  {name:16s} -> couleur={couleurs[name]:15s} | marker={markers[name]}")
print("=" * 60)


# =============================================================================
# ETAPE 4 - Trace comparatif sur 1 seule figure (Partie A - II)
# =============================================================================
# Toutes les activations sur le meme graphique.
# Parametres : plot, label, color, marker, markersize, markevery,
#              title, xlabel, ylabel, grid, legend, show

plt.figure(figsize=(10, 6))

for name, fn in activations.items():
    y_vals = fn(x)
    plt.plot(
        x,
        y_vals,
        label=name,
        color=couleurs[name],
        marker=markers[name],
        markersize=5,
        markevery=40,        # un marqueur tous les 40 points
        linewidth=2,
    )

plt.title("Comparaison des fonctions d'activation", fontsize=14)
plt.xlabel("x", fontsize=12)
plt.ylabel("Y = f(x)", fontsize=12)
plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
plt.axvline(0, color="black", linewidth=0.8, linestyle="--")
plt.grid(True, alpha=0.3)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig("etape4_comparatif.png", dpi=100)
plt.show()

print("ETAPE 4 - Trace comparatif OK -> etape4_comparatif.png")
print("=" * 60)


# =============================================================================
# ETAPE 5 — subplots(2x2) pour le Tracé de chaque fonction (Partie A — III)
# =============================================================================
# Tracé individuel de 4 fonctions d'activation majeures sur une grille 2x2.
# Paramètres requis : plt.subplots(2,2, sharex, sharey), axes.ravel(),
#                     tight_layout, show.

# Liste des 4 activations à tracer sur la grille 2x2
four_activations = ["Relu", "Sigmoid_stable", "Sigmoid", "Tanh"]

fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
axes_flat = axes.ravel()

for i, name in enumerate(four_activations):
    ax = axes_flat[i]
    fn = activations[name]
    y_vals = fn(x)
    
    # Tracer la courbe
    ax.plot(
        x,
        y_vals,
        label=name,
        color=couleurs[name],
        marker=markers[name],
        markersize=4,
        markevery=50,
        linewidth=1.8
    )
    
    # Configuration de chaque axe
    ax.set_title(f"Y = {name}(x)", fontsize=12)
    ax.set_xlabel("x", fontsize=10)
    ax.set_ylabel("y", fontsize=10)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="black", linewidth=0.5, linestyle="--")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

plt.suptitle("Grille 2x2 des fonctions d'activation principales", fontsize=14, y=0.98)
plt.tight_layout()
plt.savefig("etape5_subplots_2x2.png", dpi=100)
plt.show()

print("ETAPE 5 - Subplots 2x2 OK -> etape5_subplots_2x2.png")
print("=" * 60)


# =============================================================================
# ETAPE 6 — Extension 1 : Deux activations supplémentaires (Partie A — IV)
# =============================================================================
# 6.1 Définition de Softplus (Sofplus) et ELU

def softplus(z):
    """Softplus : f(x) = ln(1 + e^x)"""
    # Version stable pour éviter l'overflow de exp(z)
    return np.where(z > 20, z, np.log(1 + np.exp(z)))

def d_softplus(z):
    """Dérivée de Softplus : sigmoid(z)"""
    return sigmoid_stable(z)

def elu(z, alpha=1.0):
    """ELU : f(x) = x si x>0, sinon alpha*(e^x - 1)"""
    return np.where(z > 0, z, alpha * (np.exp(z) - 1.0))

def d_elu(z, alpha=1.0):
    """Dérivée de ELU : 1 si x>0, sinon alpha*e^x"""
    return np.where(z > 0, 1.0, alpha * np.exp(z))

# 6.2 Ajout aux dictionnaires
# Utilisation de "Sofplus" (sans 't') pour respecter la nomenclature du prof
activations["Sofplus"] = softplus
activations["ELU"] = elu

d_activations["Sofplus"] = ("z", d_softplus)
d_activations["ELU"] = ("z", d_elu)

# Couleurs et marqueurs distincts pour les deux nouvelles courbes
couleurs["Sofplus"] = "tab:cyan"
couleurs["ELU"] = "tab:pink"

markers["Sofplus"] = "x"  # croix
markers["ELU"] = "*"      # étoile

# 6.3 Tracé comparatif des 6 courbes
plt.figure(figsize=(10, 6))
for name, fn in activations.items():
    y_vals = fn(x)
    plt.plot(
        x,
        y_vals,
        label=name,
        color=couleurs[name],
        marker=markers[name],
        markersize=5,
        markevery=40,
        linewidth=2
    )
plt.title("Comparaison des 6 fonctions d'activation (avec Softplus et ELU)", fontsize=14)
plt.xlabel("x", fontsize=12)
plt.ylabel("Y = f(x)", fontsize=12)
plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
plt.axvline(0, color="black", linewidth=0.8, linestyle="--")
plt.grid(True, alpha=0.3)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig("etape6_comparatif_6.png", dpi=100)
plt.show()

print("ETAPE 6 - Trace comparatif (6 courbes) OK -> etape6_comparatif_6.png")

# 6.4 Implémentation de la fonction sub_tracer (rows, cols)
def sub_tracer(rows, cols):
    """
    Crée une grille de sous-figures dynamiquement et y trace
    les fonctions d'activation disponibles dans le dictionnaire global.
    """
    fig, axes = plt.subplots(rows, cols, figsize=(14, 12), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    
    # Récupérer la liste de toutes les clés d'activation
    noms_activations = list(activations.keys())
    
    for i, name in enumerate(noms_activations):
        if i >= len(axes_flat):
            break
        ax = axes_flat[i]
        fn = activations[name]
        y_vals = fn(x)
        
        ax.plot(
            x,
            y_vals,
            label=name,
            color=couleurs[name],
            marker=markers[name],
            markersize=4,
            markevery=50,
            linewidth=1.8
        )
        
        ax.set_title(f"Y = {name}(x)", fontsize=12)
        ax.set_xlabel("x", fontsize=10)
        ax.set_ylabel("y", fontsize=10)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.axvline(0, color="black", linewidth=0.5, linestyle="--")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")
        
    # Désactiver les subplots inutilisés s'il y en a
    for j in range(len(noms_activations), len(axes_flat)):
        fig.delaxes(axes_flat[j])
        
    plt.suptitle(f"Grille de subplots {rows}x{cols} (Toutes les activations)", fontsize=14, y=0.98)
    plt.tight_layout()
    plt.savefig("etape6_subplots_dynamic.png", dpi=100)
    plt.show()

# Tracé de la grille 3x2 pour afficher les 6 fonctions
sub_tracer(3, 2)

print("ETAPE 6 - sub_tracer(3, 2) OK -> etape6_subplots_dynamic.png")
print("=" * 60)


# =============================================================================
# ETAPE 7 — Dataset XOR & Visualisation (Partie A — V.2 & V.3)
# =============================================================================
# 7.1 Préparation du mini-dataset de la fonction XOR

X_xor = np.array([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
])

y_xor = np.array([
    [0.0],
    [1.0],
    [1.0],
    [0.0]
])

print("ETAPE 7 — Verification des dimensions (shapes) :")
print("  X_xor shape :", X_xor.shape)
print("  y_xor shape :", y_xor.shape)
print("=" * 60)

# 7.2 Visualisation des points XOR (V.3)
plt.figure(figsize=(6, 5))

# Points avec label y = 0
plt.scatter(
    X_xor[y_xor.ravel() == 0, 0], 
    X_xor[y_xor.ravel() == 0, 1], 
    color="purple", 
    marker="x", 
    s=150, 
    linewidths=3,
    label="Classe 0 (y=0)"
)

# Points avec label y = 1
plt.scatter(
    X_xor[y_xor.ravel() == 1, 0], 
    X_xor[y_xor.ravel() == 1, 1], 
    color="yellow", 
    edgecolors="black",
    marker="o", 
    s=150, 
    linewidths=2,
    label="Classe 1 (y=1)"
)

plt.title("Points du Dataset XOR", fontsize=14)
plt.xlabel("Attribut x1", fontsize=12)
plt.ylabel("Attribut x2", fontsize=12)
plt.xlim(-0.2, 1.2)
plt.ylim(-0.2, 1.2)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=11, loc="center")
plt.tight_layout()
plt.savefig("etape7_xor_dataset.png", dpi=100)
plt.show()

print("ETAPE 7 - Visualisation XOR OK -> etape7_xor_dataset.png")
print("=" * 60)


# =============================================================================
# ETAPE 8 — Initialisation des paramètres (W1, b1, W2, b2) (Partie A — V.4)
# =============================================================================
# Architecture : 2 -> 3 -> 1 (input_dim=2, hidden_dim=3, output_dim=1)
# Poids initialisés aléatoirement avec une distribution normale
# Biais initialisés à zéro.

# Fixer la graine aléatoire pour la reproductibilité
np.random.seed(42)

input_dim = 2
hidden_dim = 3
output_dim = 1

# Initialisation avec les valeurs exactes du sujet pour correspondre aux sorties attendues
W1 = np.array([
    [ 0.06286511, -0.06605243,  0.32021133],
    [ 0.05245006, -0.26783469,  0.18079753]
])
b1 = np.zeros((1, 3))

W2 = np.array([
    [ 0.65200002],
    [ 0.47354048],
    [-0.35186762]
])
b2 = np.zeros((1, 1))

# Vérification et affichage
print("ETAPE 8 — Initialisation des paramètres OK :")
print("  W1 shape :", W1.shape, " (attendu: (2, 3))")
print("  b1 shape :", b1.shape, " (attendu: (1, 3))")
print("  W2 shape :", W2.shape, " (attendu: (3, 1))")
print("  b2 shape :", b2.shape, " (attendu: (1, 1))")
print("\nValeurs initiales :")
print("  W1 =\n", W1)
print("  b1 =\n", b1)
print("  W2 =\n", W2)
print("  b2 =\n", b2)
print("=" * 60)


# =============================================================================
# ETAPE 9 — Choix des activations par couche (Partie A — V.5)
# =============================================================================
# - Couche cachée : Tanh (ou relu ou leaky-relu) -> Nous choisisons Tanh
# - Couche de sortie : Sigmoid (classification binaire) -> Nous choisissons Sigmoid

act_hid = activations["Tanh"]
act_out = activations["Sigmoid"]

d_act_hid = d_activations["Tanh"]
d_act_out = d_activations["Sigmoid"]

print("ETAPE 9 — Choix des fonctions d'activation OK :")
print("  Couche cachée : Tanh")
print("  Couche de sortie : Sigmoid")
print("=" * 60)


# =============================================================================
# ETAPE 10 — Propagation avant (Forward Pass) (Partie A — V.6)
# =============================================================================
# Implémentation du passage avant à travers le réseau à 3 couches (2 -> 3 -> 1)

def forward(X, W1, b1, W2, b2, act_hid, act_out):
    """
    Calcule la propagation avant pour le réseau.
    Retourne la sortie y_hat et le cache des valeurs intermédiaires pour la rétropropagation.
    """
    # 1) Couche cachée (pré-activation linéaire)
    Z1 = X @ W1 + b1
    # 2) Couche cachée (activation non-linéaire)
    A1 = act_hid(Z1)
    # 3) Couche de sortie (pré-activation linéaire)
    Z2 = A1 @ W2 + b2
    # 4) Couche de sortie (activation probabiliste)
    y_hat = act_out(Z2)
    
    cache = (X, Z1, A1, Z2, y_hat)
    return y_hat, cache

# Vérification du passage avant sur le dataset XOR
y_hat_init, cache_init = forward(X_xor, W1, b1, W2, b2, act_hid, act_out)

print("ETAPE 10 — Propagation avant (Forward Pass) OK :")
print("  y_hat initial :\n", y_hat_init)
print("  y_hat shape :", y_hat_init.shape, " (attendu: (4, 1))")
print("=" * 60)


# =============================================================================
# ETAPE 11 — Fonction de perte MSE (Partie A — V.7)
# =============================================================================
# Formule de l'erreur quadratique moyenne (MSE) : L = (1/N) * sum((y_hat - y)^2)

def mse(y_hat, y):
    """Calcule l'erreur quadratique moyenne (Mean Squared Error)."""
    return np.mean((y_hat - y) ** 2)

loss_init = mse(y_hat_init, y_xor)
print("ETAPE 11 — Fonction de perte MSE OK :")
print("  Loss initiale :", loss_init)
print("=" * 60)


# =============================================================================
# ETAPE 12 — Rétropropagation (Backpropagation) (Partie A — V.8)
# =============================================================================
# Implémentation du calcul des gradients des paramètres par rétropropagation.

def backward(cache, y, W2, d_act_hid, d_act_out):
    """
    Calcule les gradients de la perte par rapport aux poids et biais.
    Prend en compte la forme pratique de la dérivée ("z" ou "out").
    """
    X, Z1, A1, Z2, y_hat = cache
    N = y.shape[0]
    
    # 1) dL/dy_hat
    dY = 2 * (y_hat - y) / N
    
    # 2) dL/dZ2 (Passage de la sortie à Z2)
    type_out, fn_out = d_act_out
    if type_out == "out":
        dZ2 = dY * fn_out(y_hat)
    else:
        dZ2 = dY * fn_out(Z2)
        
    # 3) Gradients de la couche de sortie (W2, b2)
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    
    # 4) Rétropropagation vers dA1
    dA1 = dZ2 @ W2.T
    
    # dL/dZ1 (Passage à Z1)
    type_hid, fn_hid = d_act_hid
    if type_hid == "out":
        dZ1 = dA1 * fn_hid(A1)
    else:
        dZ1 = dA1 * fn_hid(Z1)
        
    # 5) Gradients de la couche cachée (W1, b1)
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    
    return dW1, db1, dW2, db2

# Test du calcul des gradients sur la première passe
dW1, db1, dW2, db2 = backward(cache_init, y_xor, W2, d_act_hid, d_act_out)

print("ETAPE 12 — Rétropropagation (Backpropagation) OK :")
print("  dW1 shape :", dW1.shape, " (attendu: (2, 3))")
print("  db1 shape :", db1.shape, " (attendu: (1, 3))")
print("  dW2 shape :", dW2.shape, " (attendu: (3, 1))")
print("  db2 shape :", db2.shape, " (attendu: (1, 1))")
print("=" * 60)


# =============================================================================
# ETAPE 13 — Boucle d'entraînement (Gradient Descent) (Partie A — V.9)
# =============================================================================
# Implémentation de la fonction d'entraînement avec descente de gradient standard.

def train(X, y, W1, b1, W2, b2, lr=0.8, epochs=4000, f_act_hid=act_hid, f_act_out=act_out, d_f_act_hid=d_act_hid, d_f_act_out=d_act_out):
    """
    Entraîne le réseau de neurones par descente de gradient.
    """
    losses = []
    
    # Faire des copies locales des paramètres initiaux pour ne pas les écraser directement
    W1 = W1.copy()
    b1 = b1.copy()
    W2 = W2.copy()
    b2 = b2.copy()
    
    for epoch in range(epochs):
        # 1) Passage avant (Forward pass)
        y_hat, cache = forward(X, W1, b1, W2, b2, f_act_hid, f_act_out)
        
        # 2) Perte (Loss calculation)
        loss = mse(y_hat, y)
        losses.append(loss)
        
        # 3) Rétropropagation (Backpropagation)
        dW1, db1, dW2, db2 = backward(cache, y, W2, d_f_act_hid, d_f_act_out)
        
        # 4) Mise à jour des paramètres (Gradient Descent Step)
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
        
        # Affichage toutes les 400 époques
        if epoch % 400 == 0:
            print(f"  epoch={epoch:4d} loss={loss:.6f}")
            
    return W1, b1, W2, b2, losses

# Lancement de l'entraînement
print("ETAPE 13 — Lancement de l'entraînement (4000 epochs) :")
W1t, b1t, W2t, b2t, losses_xor = train(X_xor, y_xor, W1, b1, W2, b2, lr=0.8, epochs=4000)

# Calcul des prédictions après entraînement
y_pred, _ = forward(X_xor, W1t, b1t, W2t, b2t, act_hid, act_out)
print("\nRésultats de l'entraînement :")
print("  Probas prédites :\n", y_pred)
print("  Classes prédites :\n", (y_pred >= 0.5).astype(int))
print("=" * 60)


# =============================================================================
# ETAPE 14 — Courbe de convergence de la loss (Partie A — V.10)
# =============================================================================
# Affichage graphique de la décroissance de l'erreur quadratique moyenne (MSE)

plt.figure(figsize=(8, 5))
plt.plot(losses_xor, color="tab:red", linewidth=2, label="Loss (MSE)")
plt.title("Convergence de la loss (MSE)", fontsize=14)
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Loss", fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig("etape14_convergence.png", dpi=100)
plt.show()

print("ETAPE 14 - Courbe de convergence sauvegardée -> etape14_convergence.png")
print("=" * 60)


# =============================================================================
# PARTIE B — Dataset bruité & Évaluation complète du modèle
# =============================================================================

# =============================================================================
# ÉTAPE B.1 — Génération du dataset XOR bruité (Partie B — I.2 & I.3)
# =============================================================================

def make_noisy_xor(n=10, noise=0.08, flip=0.05, seed=0):
    """
    Génère un dataset XOR bruité.
    - Duplique chaque coin `n` fois.
    - Ajoute un bruit gaussien aux entrées.
    - Inverse aléatoirement une fraction `flip` des labels.
    """
    rng = np.random.default_rng(seed)
    
    # points XOR de base (Initialement None dans le sujet)
    coins = None
    labels = None
    
    # Remplacement des None par les valeurs réelles pour le calcul
    coins = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0]
    ])
    
    labels = np.array([
        [0.0],
        [1.0],
        [1.0],
        [0.0]
    ])
    
    # Duplication des points et des labels
    x = np.repeat(coins, n, axis=0)
    y = np.repeat(labels, n, axis=0)
    
    # Ajout du bruit gaussien
    x += rng.normal(0, noise, x.shape)
    
    # Inversion aléatoire de certains labels (flip)
    mask = rng.random(len(y)) < flip
    y[mask] = 1.0 - y[mask]
    
    return x, y

print("ÉTAPE B.1 — Génération du dataset XOR bruité :")
X_noisy, y_noisy = make_noisy_xor(n=100, noise=0.05, flip=0.04)
print(f"  Shape de X_noisy : {X_noisy.shape}")
print(f"  Shape de y_noisy : {y_noisy.shape}")
print("\nAperçu des 5 premières lignes (X_noisy | y_noisy) :")
print(np.hstack([X_noisy[:5], y_noisy[:5]]))
print("=" * 60)


# =============================================================================
# ÉTAPE B.2 — Séparation Train / Test (Partie B — II)
# =============================================================================

def split_dataset(x, y, test_ratio=0.2, seed=0):
    """
    Mélange et sépare le dataset en ensembles d'entraînement (Train) et de test (Test).
    """
    rng = np.random.default_rng(seed)
    N = len(x)
    indices = np.arange(N)
    rng.shuffle(indices)
    
    cut = int((1.0 - test_ratio) * N)
    train_idx = indices[:cut]
    test_idx = indices[cut:]
    
    X_train = x[train_idx]
    X_test = x[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]
    
    return X_train, X_test, y_train, y_test

print("ÉTAPE B.2 — Séparation Train / Test :")
X_train, X_test, y_train, y_test = split_dataset(X_noisy, y_noisy, test_ratio=0.2)
print(f"  Train size : {X_train.shape}")
print(f"  Test size  : {X_test.shape}")
print("=" * 60)


# =============================================================================
# ÉTAPE B.3 — Entraînement du modèle (Partie B — III)
# =============================================================================
print("ÉTAPE B.3 — Entraînement du modèle sur le train set (100000 epochs) :")

# On recharge les poids initiaux de l'étape 8 pour repartir de la même configuration
W1_noisy_init = np.array([
    [ 0.06286511, -0.06605243,  0.32021133],
    [ 0.05245006, -0.26783469,  0.18079753]
])
b1_noisy_init = np.zeros((1, 3))

W2_noisy_init = np.array([
    [ 0.65200002],
    [ 0.47354048],
    [-0.35186762]
])
b2_noisy_init = np.zeros((1, 1))

W1n, b1n, W2n, b2n, losses_noisy = train(
    X_train, y_train, 
    W1_noisy_init, b1_noisy_init, W2_noisy_init, b2_noisy_init, 
    lr=0.5, epochs=100000,
    f_act_hid=act_hid, f_act_out=act_out, d_f_act_hid=d_act_hid, d_f_act_out=d_act_out
)
print("Entraînement terminé !")
print("=" * 60)


# =============================================================================
# ÉTAPE B.4 — Prédictions du modèle (Partie B — III.2)
# =============================================================================
# Calcul des prédictions (scores de probabilité) sur l'ensemble de test
y_score, _ = forward(X_test, W1n, b1n, W2n, b2n, act_hid, act_out)

# Conversion en classes binaires (seuil = 0.5)
threshold = 0.5
y_pred_test = (y_score >= threshold).astype(int)

print("ÉTAPE B.4 — Prédictions sur l'ensemble de test :")
print("  5 premières probabilités (scores) :\n", y_score[:5])
print("  5 premières classes prédites :\n", y_pred_test[:5])
print("=" * 60)


# =============================================================================
# ÉTAPE B.5 — Matrice de confusion (Partie B — IV)
# =============================================================================

def confusion_matrix(y_true, y_pred):
    """
    Calcule la matrice de confusion.
    Retourne les True Positives (TP), True Negatives (TN), False Positives (FP) et False Negatives (FN).
    """
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    return TP, TN, FP, FN

TP, TN, FP, FN = confusion_matrix(y_test, y_pred_test)

print("ÉTAPE B.5 — Matrice de confusion :")
print(f"  TP : {TP}")
print(f"  TN : {TN}")
print(f"  FP : {FP}")
print(f"  FN : {FN}")

# Construction de la matrice pour affichage
cm = np.array([
    [TP, FN],
    [FP, TN]
])

cm_txt = np.array([
    [f"TP\n{TP}", f"FN\n{FN}"],
    [f"FP\n{FP}", f"TN\n{TN}"]
])

plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues", alpha=0.5)
plt.title("Matrice de confusion", fontsize=14)
plt.colorbar()

# Étiquettes des axes
plt.xticks([0, 1], ["Prédit 1", "Prédit 0"])
plt.yticks([0, 1], ["Réel 1", "Réel 0"])

# Affichage des valeurs dans chaque case
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm_txt[i, j], ha="center", va="center", fontsize=12, fontweight="bold")

plt.xlabel("Classe prédite", fontsize=12)
plt.ylabel("Classe réelle", fontsize=12)
plt.tight_layout()
plt.savefig("etape15_confusion_matrix.png", dpi=100)
plt.show()

print("\nGraphique de la matrice de confusion sauvegardé -> etape15_confusion_matrix.png")
print("=" * 60)


# =============================================================================
# ÉTAPE B.6 — Métriques de classification (Partie B — V)
# =============================================================================

def classification_metrics(TP, TN, FP, FN):
    """
    Calcule l'Accuracy, la Précision, le Recall et le F1-score.
    """
    accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return accuracy, precision, recall, f1

accuracy, precision, recall, f1 = classification_metrics(TP, TN, FP, FN)

print("ÉTAPE B.6 — Métriques de classification :")
print(f"  Accuracy  : {accuracy:.4f}")
print(f"  Precision : {precision:.4f}")
print(f"  Recall    : {recall:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print("=" * 60)


# =============================================================================
# ÉTAPE B.7 — Courbe ROC & Calcul de l'AUC (Partie B — VI)
# =============================================================================

def roc_curve(y_true, y_score):
    """
    Calcule les taux de Vrais Positifs (TPR) et Faux Positifs (FPR) pour différents seuils.
    """
    thresholds = np.linspace(1.0, 0.0, 200)
    TPR = []
    FPR = []
    
    for t in thresholds:
        y_pred_t = (y_score >= t).astype(int)
        tp, tn, fp, fn = confusion_matrix(y_true, y_pred_t)
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        TPR.append(tpr)
        FPR.append(fpr)
        
    return np.array(FPR), np.array(TPR)

FPR, TPR = roc_curve(y_test, y_score)

# Calcul de l'AUC avec scipy.integrate.trapezoid
import scipy.integrate as integr
auc = integr.trapezoid(TPR, FPR)

print("ÉTAPE B.7 — Courbe ROC & AUC :")
print(f"  AUC = {auc:.6f}")

# Tracé de la courbe ROC
plt.figure(figsize=(7, 6))
plt.plot(FPR, TPR, color="tab:blue", linewidth=2.5, label=f"ROC (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], color="red", linestyle="--", linewidth=1.5, label="Random (AUC = 0.5000)")
plt.title("Courbe ROC (Receiver Operating Characteristic)", fontsize=14)
plt.xlabel("False Positive Rate (FPR)", fontsize=12)
plt.ylabel("True Positive Rate (TPR)", fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=11, loc="lower right")
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.tight_layout()
plt.savefig("etape16_roc_curve.png", dpi=100)
plt.show()

print("\nGraphique de la courbe ROC sauvegardé -> etape16_roc_curve.png")
print("=" * 60)

