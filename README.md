
# 🚗 RoadAnomaly — Détection et localisation des obstacles routiers

Projet de **Deep Learning** consacré à la détection d'obstacles inattendus dans des scènes routières. Le système réalise une **segmentation sémantique binaire** : chaque pixel est classé comme appartenant au fond ou à une anomalie (animal, rocher, cône, objet perdu ou véhicule atypique).

Ce projet compare trois architectures :
- **U-Net avec encodeur ResNet18**
- **SAM ViT-B (Segment Anything Model)**
- **DeepLabV3+ avec MobileNetV2**

> **Meilleur résultat obtenu :** DeepLabV3+ avec un IoU anomalie de 0,6466 et un Dice/F1 de 0,7854.

---

## 📌 Sommaire

1. Présentation du projet
2. Dataset
3. Structure du dépôt
4. Méthodologie
5. Architectures étudiées
6. Résultats expérimentaux
7. Visualisations
8. Analyse critique
9. Installation et exécution
10. Perspectives d'amélioration
11. Références

---

## 1. Présentation du projet

L'objectif est de détecter et localiser automatiquement les obstacles inhabituels présents dans des scènes routières.

La segmentation est binaire :

- **Classe 0 :** fond (route, bâtiments, végétation, environnement).
- **Classe 1 :** anomalie (animal, obstacle, cône, objet perdu, véhicule atypique).

Le système génère un masque de segmentation permettant de visualiser précisément la position des obstacles.

## 2. Dataset

Le projet utilise le dataset **RoadAnomaly**, proposé par Lis et al. (ICCV 2019).

### Caractéristiques

- 60 images de scènes routières réelles.
- 60 masques d'annotation pixel par pixel.
- Images au format WebP.
- Masques au format PNG.
- Valeur 0 : fond.
- Valeur 2 : anomalie.

### Répartition par catégorie

| Catégorie | Nombre d'images |
|---|---:|
| Animals | 31 |
| Obstacles | 15 |
| Cones | 8 |
| Lost | 3 |
| Vehicle | 3 |
| **Total** | **60** |

Le dataset présente un déséquilibre entre les catégories et entre les pixels du fond et ceux des anomalies.

### Prétraitement

Les opérations réalisées sont :

- Vérification de la correspondance entre images et masques.
- Split stratifié par catégorie avec `seed = 42`.
- Redimensionnement des images et des masques.
- Binarisation des masques (`masque == 2`).
- Normalisation ImageNet.
- Augmentation des données : flip horizontal, luminosité et contraste.

Le split original comprend :
- 41 images d'entraînement.
- 7 images de validation.
- 12 images de test.

Un dataset augmenté `NewData` est également utilisé :
- 2 234 images train.
- 32 images validation.
- 60 images test.

## 3. Structure du dépôt

```text
RoadAnomaly/
│
├── DATA.zip
├── README.md
├── Data_preprocessing.ipynb
├── Détection des obstacles SAM_FUNet.ipynb
├── localisation des obstacles.ipynb
├── detection.png
└── localisation.png
```

### Description des fichiers

| Fichier | Description |
|---|---|
| `DATA.zip` | Dataset utilisé dans le projet |
| `Data_preprocessing.ipynb` | Prétraitement et préparation des données |
| `Détection des obstacles SAM_FUNet.ipynb` | Entraînement et comparaison U-Net et SAM |
| `localisation des obstacles.ipynb` | Entraînement et évaluation DeepLabV3+ |
| `detection.png` | Visualisation des résultats de détection |
| `localisation.png` | Visualisation des résultats de localisation |

## 4. Méthodologie

### 4.1 Prétraitement des données

Le prétraitement comprend :

1. Chargement des images et des masques.
2. Vérification des annotations.
3. Séparation stratifiée des données.
4. Redimensionnement.
5. Binarisation des masques.
6. Normalisation ImageNet.
7. Augmentation des données d'entraînement.

### 4.2 Fonctions de perte

Pour traiter le déséquilibre des classes, plusieurs fonctions de perte sont utilisées :

- **U-Net et SAM :** Cross Entropy pondérée + Dice Loss.
- **DeepLabV3+ :** BCE pondérée + Dice Loss.

### 4.3 Métriques d'évaluation

Les performances sont évaluées avec :

| Métrique | Description |
|---|---|
| IoU | Intersection over Union |
| Dice / F1 | Recouvrement entre prédiction et vérité terrain |
| Précision | Proportion des prédictions positives correctes |
| Rappel | Proportion des anomalies détectées |
| mIoU | Moyenne des IoU des deux classes |
| Spécificité | Capacité à reconnaître le fond |
| Accuracy | Exactitude globale au niveau pixel |

## 5. Architectures étudiées

### 5.1 U-Net avec ResNet18

- Architecture : U-Net.
- Encodeur : ResNet18 pré-entraîné sur ImageNet.
- Nombre de paramètres : 14,33 millions.
- Résolution : 512 × 512.
- Optimiseur : AdamW.
- Learning rate : `1e-4`.
- Entraînement : 2 époques.

**Avantage :** les connexions de saut permettent de conserver les détails spatiaux et de localiser les petits obstacles.

### 5.2 SAM ViT-B

- Encodeur : SAM ViT-B gelé.
- Décodeur convolutionnel entraîné.
- Nombre total de paramètres : 94,12 millions.
- Paramètres entraînables : 4,45 millions.
- Résolution : 1024 × 1024 pour l'entrée de l'encodeur.
- Optimiseur : AdamW.
- Learning rate : `1e-3`.
- Entraînement : 15 époques.

**Avantage :** exploiter les représentations visuelles générales apprises par Segment Anything.

### 5.3 DeepLabV3+ avec MobileNetV2

- Architecture : DeepLabV3+.
- Encodeur : MobileNetV2 pré-entraîné.
- Résolution : 256 × 256.
- Optimiseur : AdamW.
- Learning rate : `3e-4`.
- Weight decay : `1e-4`.
- Entraînement : 15 époques.
- Scheduler : Cosine.
- Seuil optimal de segmentation : `0.65`.

**Avantage :** le module ASPP exploite le contexte à plusieurs échelles pour améliorer la localisation des anomalies.

## 6. Résultats expérimentaux

L'évaluation est réalisée sur 60 images de test avec un GPU Tesla T4.

### 6.1 Comparaison des modèles

| Modèle | IoU anomalie | Dice / F1 | Précision | Rappel | Accuracy |
|---|---:|---:|---:|---:|---:|
| U-Net ResNet18 | 0.6096 | 0.7575 | 0.7179 | 0.8016 | 0.9247 |
| SAM ViT-B | 0.5138 | 0.6789 | 0.7175 | 0.6441 | 0.9107 |
| **DeepLabV3+** | **0.6466** | **0.7854** | **0.7626** | **0.8095** | **0.9352** |

### 6.2 Résultats complémentaires

| Modèle | mIoU | Spécificité | Inférence |
|---|---:|---:|---:|
| U-Net ResNet18 | 0.7622 | 0.9459 | 27.13 ms/image |
| SAM ViT-B | 0.7076 | 0.9564 | 520.83 ms/image |

### 6.3 Interprétation

- **DeepLabV3+** obtient les meilleurs résultats globaux.
- **U-Net** présente un bon rappel et une vitesse d'inférence intéressante.
- **SAM** est plus lent et moins performant dans cette configuration expérimentale.

Les protocoles d'entraînement étant différents, cette comparaison reste indicative.

## 7. Visualisations

### 7.1 Résultats de détection

![Résultats de détection des obstacles](detection.png)

*Figure 1 — Visualisation de la détection des obstacles routiers.*

### 7.2 Résultats de localisation

![Résultats de localisation des obstacles](localisation.png)

*Figure 2 — Visualisation de la localisation des obstacles routiers.*

## 8. Analyse critique

DeepLabV3+ obtient les meilleures performances dans les expériences réalisées, notamment grâce à son contexte multi-échelle et à l'optimisation du seuil de segmentation.

U-Net reste une solution intéressante grâce à sa rapidité et à son bon rappel.

SAM présente des limites dans cette application : la segmentation générale d'objets ne permet pas nécessairement de distinguer les objets anormaux des objets habituels dans une scène routière.

### Limites du projet

- Taille réduite du dataset original.
- Déséquilibre des catégories.
- Différences entre les protocoles expérimentaux.
- Jeu de validation limité.
- Difficulté à détecter des anomalies réellement inédites.

## 9. Installation et exécution

Le projet est conçu pour fonctionner avec **Google Colab et un GPU**.

### 9.1 Installation des dépendances

```bash
pip install torch torchvision segmentation-models-pytorch opencv-python-headless \
pillow numpy pandas matplotlib scikit-learn tqdm

pip install git+https://github.com/facebookresearch/segment-anything.git
```

### 9.2 Télécharger le checkpoint SAM

```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

### 9.3 Ordre d'exécution

1. Décompresser `DATA.zip`.
2. Exécuter `Data_preprocessing.ipynb`.
3. Générer le dataset augmenté `NewData`.
4. Exécuter `Détection des obstacles SAM_FUNet.ipynb`.
5. Exécuter `localisation des obstacles.ipynb`.

Les notebooks utilisent `SEED = 42` pour améliorer la reproductibilité.

## 10. Perspectives d'amélioration

- Uniformiser les protocoles d'entraînement.
- Augmenter le nombre d'époques de U-Net.
- Effectuer un fine-tuning partiel de SAM.
- Utiliser une validation croisée.
- Ajouter des métriques par catégorie.
- Tester des approches non supervisées.
- Évaluer les modèles sur Fishyscapes et Lost and Found.
- Améliorer la détection des petits obstacles.

## 11. Références

1. Lis, K., Nakka, K., Fua, P., & Salzmann, M. (2019). *Detecting the Unexpected via Image Resynthesis*. ICCV.
2. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
3. Chen, L.-C. et al. (2018). *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation*. ECCV.
4. Kirillov, A. et al. (2023). *Segment Anything*. ICCV.
5. [Segmentation Models PyTorch](https://github.com/qubvel/segmentation_models_pytorch).

---

**Projet réalisé dans le cadre du module Deep Learning.**
