# TP : Modèles Génératifs avec PyTorch (MNIST)

Ce dépôt contient l'implémentation, l'entraînement et l'évaluation comparative des principales familles de **modèles génératifs profonds** appliqués au jeu de données **MNIST** ($28 \times 28$ pixels en niveaux de gris), réalisés avec **PyTorch** et gérés avec **uv**.

## 📋 Contenu du TP (`Modeles_generatifs_mnist.ipynb`)

1. **Chargement et exploration des données (MNIST)**

   * Téléchargement via `torchvision.datasets.MNIST`, normalisation et mise en batch via `DataLoader`.

   * Visualisation d'échantillons et vérification de la distribution des classes.

2. **Modèle Discriminatif (Baseline)**

   * Perceptron multicouche (MLP) apprenant $P(y \mid x)$.

   * Évaluation de la précision (*Accuracy*) sur le jeu de test avec `torcheval`.

   * Utilisation ultérieure comme évaluateur externe de netteté et de diversité pour les images générées.

3. **Auto-Encodeur (AE)**

   * Compression non supervisée dans un espace latent 2D ($784 \rightarrow 256 \rightarrow 64 \rightarrow 2 \rightarrow 64 \rightarrow 256 \rightarrow 784$).

   * Évaluation de la reconstruction (MSE) et projection des chiffres dans l'espace latent 2D.

4. **Auto-Encodeur Variationnel (VAE)**

   * Régularisation de l'espace latent vers une loi normale centrée réduite $\mathcal{N}(0, I)$ via l'**astuce de reparamétrisation** et la perte **ELBO** (Reconstruction + Divergence KL).

   * Exploration continue de l'espace latent 2D par échantillonnage sur grille.

5. **GAN (Generative Adversarial Network)**

   * Entraînement adversarial entre un **Générateur** ($z \sim \mathcal{N}(0, I) \mapsto \hat{x}$) et un **Discriminateur** ($x \mapsto [0, 1]$) avec perte `BCEWithLogitsLoss`.

   * Génération d'échantillons synthétiques à partir de bruit gaussien.

6. **Modèle de Diffusion (DDPM simplifié)**

   * Processus direct (*Forward*) d'ajout progressif de bruit gaussien sur $T = 200$ étapes.

   * Apprentissage d'un réseau de débruitage conditionné par le pas de temps $\epsilon_\theta(x_t, t)$ et échantillonnage itératif inverse (*Reverse*).

7. **Modèle Autorégressif (PixelCNN)**

   * Factorisation exacte de la vraisemblance pixel par pixel : $P(x) = \prod_{i=1}^{784} P(x_i \mid x_{<i})$.

   * Utilisation de convolutions masquées (`MaskedConv2d` de types A et B) sur MNIST binarisé et génération séquentielle.

8. **Évaluation quantitative comparative**

   * Comparaison des modèles sur la netteté (confiance moyenne du classifieur discriminatif) et la diversité des chiffres générés (entropie de Shannon sur les 10 classes).

## 📊 Synthèse Comparative des Approches

| Famille de modèle | Principe de génération | Points forts | Limites | 
| ----- | ----- | ----- | ----- | 
| **VAE** | Décodage depuis un espace latent régularisé $\mathcal{N}(0, I)$ | Espace latent continu, interpolation fluide, entraînement stable | Images générées légèrement floues | 
| **GAN** | Jeu minimax entre Générateur et Discriminateur | Rendu visuel très net, génération rapide en une seule passe | Entraînement sensible, risque de *mode collapse* | 
| **Diffusion (DDPM)** | Débruitage itératif sur $T$ étapes depuis du bruit pur | Très haute qualité visuelle et grande diversité | Échantillonnage lent ($T$ passes avant séquentielles) | 
| **Autorégressif (PixelCNN)** | Prédiction séquentielle pixel par pixel | Calcul exact de la vraisemblance ($P(x)$) | Génération lente ($28 \times 28 = 784$ itérations) | 

## 🛠️ Installation et Exécution

Ce projet utilise [**uv**](https://docs.astral.sh/uv/) pour la gestion rapide de l'environnement virtuel et des dépendances Python (`Python 3.11+`).

### 1. Cloner le dépôt

```
git clone https://github.com/Twebty/modeles-generatifs.git
cd modeles-generatifs

```

### 2. Installer les dépendances

```
uv sync

```

*(Ou manuellement si le fichier `uv.lock` n'est pas présent :)*

```
uv venv
uv add ipykernel torch torchvision matplotlib numpy torcheval pandas

```

### 3. Lancer le Notebook

1. Ouvrir le dossier dans **VS Code**.

2. Ouvrir `Modeles_generatifs_mnist.ipynb`.

3. Sélectionner l'environnement virtuel `.venv` comme noyau Jupyter (*Select Kernel*) et exécuter les cellules.

## 📁 Structure du Projet

```
modeles-generatifs/
├── Modeles_generatifs_mnist.ipynb   # Notebook principal (code, visualisations et analyses)
├── pyproject.toml                   # Configuration du projet et des dépendances (uv)
├── .gitignore                       # Exclusion de .venv/, data/ et fichiers temporaires
└── README.md                        # Documentation du projet

```