# Détection d'anomalies routières — RoadAnomaly

Projet du module **Deep Learning** : segmentation sémantique binaire des obstacles inattendus (animaux, rochers, cônes, objets perdus, véhicules atypiques) dans des scènes routières, à partir du dataset **RoadAnomaly** (Lis et al., ICCV 2019).

L'objectif est de prédire, pour chaque pixel d'une image, s'il appartient à une **anomalie** (classe 1) ou au **fond** (classe 0), puis de comparer plusieurs architectures : U-Net avec encodeur pré-entraîné, SAM (Segment Anything) adapté à la segmentation sémantique, et DeepLabV3+.

---

## Sommaire

1. [Dataset](#1-dataset)
2. [Structure du dépôt](#2-structure-du-dépôt)
3. [Méthodologie](#3-méthodologie)
4. [Modèles implémentés](#4-modèles-implémentés)
5. [Résultats](#5-résultats)
6. [Analyse critique](#6-analyse-critique)
7. [Installation et exécution](#7-installation-et-exécution)
8. [Pistes d'amélioration](#8-pistes-damélioration)
9. [Références](#9-références)

---

## 1. Dataset

**RoadAnomaly** contient **60 images** de scènes routières réelles, chacune accompagnée d'une annotation pixel par pixel.

| Élément | Détail |
|---|---|
| Images | `frames/<nom>.webp` |
| Masques | `frames/<nom>.labels/labels_semantic.png` |
| Codage du masque | `0` = fond, `2` = anomalie |
| Correspondance image/masque | 60/60, aucune image sans masque |

Les catégories sont extraites du préfixe du nom de fichier (`animals03_...` → `animals`) :

| Catégorie | Images |
|---|---|
| animals | 31 |
| obstacles | 15 |
| cones | 8 |
| lost | 3 |
| vehicle | 3 |

Le dataset est **très petit** et **déséquilibré** (plus de la moitié des images sont des animaux). Au niveau pixel, les anomalies représentent environ **19 %** des pixels du jeu d'entraînement augmenté, le fond domine donc largement.

---

## 2. Structure du dépôt

```
.
├── Data_preprocessing.ipynb                  # Exploration, split stratifié, Dataset PyTorch
├── Détection_des_obstacles_SAM_FUNet.ipynb   # Entraînement et comparaison U-Net ResNet18 vs SAM
├── localisation_des_obstacles.ipynb          # DeepLabV3+ MobileNetV2 + optimisation du seuil
└── README.md
```

Les données et les modèles sont stockés sur Google Drive :

```
MyDrive/
├── RoadAnomaly/
│   ├── frames/                 # Dataset original (60 images + masques)
│   └── splits.json             # Répartition train/val/test sauvegardée
├── NewData/                    # Dataset augmenté utilisé pour l'entraînement
│   ├── train/frames/           # 2 234 images (augmentations)
│   ├── val/frames/             # 32 images
│   └── test/frames/            # 60 images
└── NewData_Models/
    ├── funet_best.pth
    ├── sam_best.pth
    ├── comparaison_modeles_test.csv
    └── DSO_Models_FAST/
        ├── best_deeplab.pth
        └── resultats_DSO_DeepLabV3Plus.csv
```

---

## 3. Méthodologie

### 3.1 Prétraitement (`Data_preprocessing.ipynb`)

- Vérification de la correspondance entre chaque image et son masque.
- **Split stratifié par catégorie** (seed = 42) plutôt qu'un `train_test_split` aléatoire, pour garantir que chaque catégorie rare apparaisse en test :
  - catégories de 3 images ou moins : 1 test, le reste en train ;
  - autres catégories : environ 20 % test, 15 % validation, le reste en train.
- Résultat : **41 train / 7 validation / 12 test**.
- Redimensionnement (bilinéaire pour l'image, plus proche voisin pour le masque, afin de ne pas créer de valeurs intermédiaires).
- Binarisation du masque : `anomalie = (masque == 2)`.
- Normalisation ImageNet (moyenne `[0.485, 0.456, 0.406]`, écart-type `[0.229, 0.224, 0.225]`), cohérente avec les encodeurs pré-entraînés.
- Augmentations à la volée sur le train : flip horizontal, variation de luminosité et de contraste.
- Sauvegarde des splits dans `splits.json` pour la reproductibilité.

### 3.2 Dataset augmenté (`NewData`)

Les modèles sont entraînés sur une version augmentée du dataset (`NewData`), contenant 2 234 images d'entraînement (fichiers `*_aug_XXXX.png`), 32 images de validation et 60 images de test (fichiers `*_patch_i_j.png`). Les masques y sont en 512 × 512 avec les valeurs `{0, 2}`.

> **À compléter :** le notebook générant `NewData` (augmentations et découpage en patches) n'est pas inclus dans ce dépôt. Il faut l'ajouter et préciser qu'il est appliqué **après** le split, afin de garantir l'absence de fuite entre train et test.

### 3.3 Fonction de perte

Le déséquilibre fond/anomalie est traité par une perte combinée :

- **U-Net et SAM** : `CrossEntropy` pondérée (poids `[1, 5]`) + `Dice Loss` ;
- **DeepLabV3+** : `0,5 × BCE pondérée` (poids positif calculé sur le train, plafonné à 5, ici 4,30) `+ 0,5 × Dice Loss`.

La Dice Loss optimise directement le recouvrement de la classe minoritaire, là où l'entropie croisée seule pousserait le modèle à tout prédire en fond.

### 3.4 Métriques

Toutes les métriques sont calculées **au niveau pixel** pour la classe anomalie, en accumulant la matrice de confusion sur l'ensemble du jeu de test :

| Métrique | Formule |
|---|---|
| Précision | TP / (TP + FP) |
| Rappel | TP / (TP + FN) |
| F1 / Dice | 2TP / (2TP + FP + FN) |
| IoU anomalie | TP / (TP + FP + FN) |
| mIoU | moyenne des IoU fond et anomalie |
| Spécificité | TN / (TN + FP) |
| Pixel accuracy | (TP + TN) / total |

L'IoU et le Dice de la classe anomalie sont les métriques principales : la pixel accuracy est trompeuse ici, car prédire « fond » partout donnerait déjà environ 80 %.

---

## 4. Modèles implémentés

### 4.1 U-Net avec encodeur ResNet18 (« F-UNet simplifié »)

- `segmentation_models_pytorch.Unet`, encodeur ResNet18 pré-entraîné sur ImageNet, 14,33 M paramètres.
- **Justification :** le U-Net est l'architecture de référence en segmentation ; ses *skip connections* conservent les détails spatiaux fins, utiles pour les petits obstacles. Le transfer learning depuis ImageNet compense la petite taille du dataset.
- Entrée 512 × 512, 2 époques, AdamW (lr = 1e-4), précision mixte.

### 4.2 SAM ViT-B avec décodeur sémantique

- Encodeur d'image de **SAM ViT-B gelé** (checkpoint `sam_vit_b_01ec64.pth`), entrée redimensionnée en 1024 × 1024.
- Décodeur convolutionnel léger entraîné de zéro (features 256 × 64 × 64 → masque 512 × 512).
- 94,12 M paramètres au total, dont **4,45 M entraînables**.
- **Justification :** SAM a été pré-entraîné sur plus d'un milliard de masques et produit des représentations génériques de « ce qu'est un objet », ce qui est pertinent pour détecter des objets inconnus. On évalue ici si ces features suffisent sans prompt.
- 15 époques, AdamW (lr = 1e-3).

### 4.3 DeepLabV3+ avec encodeur MobileNetV2

- `smp.DeepLabV3Plus`, encodeur MobileNetV2 pré-entraîné, sortie à 1 canal (logit anomalie).
- **Justification :** le module ASPP (convolutions dilatées à plusieurs taux) capte le contexte à plusieurs échelles, ce qui aide à distinguer un objet anormal de la route qui l'entoure, et MobileNetV2 garde le modèle léger.
- Entrée 256 × 256, 15 époques, AdamW (lr = 3e-4, weight decay 1e-4), scheduler cosinus.
- Sélection du checkpoint sur le Dice de validation.
- **Optimisation du seuil** de probabilité sur la validation (0,05 → 0,95, pas de 0,01) : seuil optimal **0,65**, appliqué ensuite au test sans le réajuster.

---

## 5. Résultats

Évaluation sur le jeu de test (**60 images**), GPU Tesla T4.

| Modèle | Résolution | Images train | Époques | IoU anomalie | Dice / F1 | Précision | Rappel | Accuracy |
|---|---|---|---|---|---|---|---|---|
| U-Net ResNet18 | 512 | 1 200 | 2 | 0,6096 | 0,7575 | 0,7179 | 0,8016 | 0,9247 |
| SAM ViT-B (encodeur gelé) | 512 | 1 200 | 15 | 0,5138 | 0,6789 | 0,7175 | 0,6441 | 0,9107 |
| **DeepLabV3+ MobileNetV2** | 256 | 800 | 15 | **0,6466** | **0,7854** | **0,7626** | **0,8095** | **0,9352** |

Compléments pour U-Net et SAM :

| Modèle | mIoU | Spécificité | Inférence (ms/image) | Paramètres (M) |
|---|---|---|---|---|
| U-Net ResNet18 | 0,7622 | 0,9459 | 27,13 | 14,33 |
| SAM ViT-B | 0,7076 | 0,9564 | 520,83 | 94,12 (4,45 entraînables) |

Les visualisations (image, masque réel, carte de probabilité, prédiction, superpositions) sont générées dans les sections « Visualisation » des notebooks.

<!-- Ajouter ici quelques figures exportées, par exemple :
![Prédictions DeepLabV3+](figures/deeplab_predictions.png)
-->

---

## 6. Analyse critique

**DeepLabV3+ obtient les meilleurs résultats** sur toutes les métriques (IoU 0,647, Dice 0,785), malgré une résolution plus faible et moins d'images d'entraînement. Deux éléments expliquent probablement cet écart : le contexte multi-échelle de l'ASPP, et l'optimisation du seuil sur la validation, dont les autres modèles ne bénéficient pas (ils utilisent un `argmax`).

**Le U-Net ResNet18 est très compétitif** compte tenu de ses 2 seules époques : rappel élevé (0,80) et inférence rapide (27 ms/image). Avec un entraînement plus long, il pourrait rattraper DeepLabV3+.

**SAM est le moins performant** et de loin le plus lent (environ 19 fois plus lent que le U-Net). Son encodeur gelé produit de bonnes frontières d'objets, mais ne sait pas ce qui est « anormal » sur une route : il segmente des objets, pas des anomalies. Son rappel plus faible (0,64) indique de nombreux obstacles manqués. La courbe de validation est instable (val loss entre 0,63 et 0,79) alors que la train loss baisse continuellement, signe de sur-apprentissage du décodeur.

**Limites de la comparaison :**

- Les protocoles diffèrent (résolution 512 vs 256, 1 200 vs 800 images, 2 vs 15 époques, seuil optimisé ou non), la comparaison n'est donc qu'indicative.
- La validation ne compte que 32 images : le choix du checkpoint et du seuil est bruité.
- Le test ne contient que 60 images issues d'un dataset original de 60 photos : les résultats ont une forte variance et peu de valeur statistique par catégorie.
- Les métriques pixel-level favorisent les grands objets ; un petit animal manqué pèse peu dans l'IoU global.
- La définition d'« anomalie » est apprise de manière supervisée : le modèle reconnaît les types d'obstacles vus en entraînement, sans garantie sur des objets réellement inédits (contrairement à l'approche par resynthèse de Lis et al.).

---

## 7. Installation et exécution

Les notebooks sont conçus pour **Google Colab avec GPU** (Exécution → Modifier le type d'exécution → GPU).

### Dépendances

```bash
pip install torch torchvision segmentation-models-pytorch opencv-python-headless \
            pillow numpy pandas matplotlib scikit-learn tqdm
pip install git+https://github.com/facebookresearch/segment-anything.git
```

Checkpoint SAM ViT-B :

```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

### Ordre d'exécution

1. Placer le dataset RoadAnomaly dans `MyDrive/RoadAnomaly/frames/`.
2. Exécuter `Data_preprocessing.ipynb` (split et `splits.json`).
3. Générer le dataset augmenté `MyDrive/NewData/` (voir section 3.2).
4. Exécuter `Détection_des_obstacles_SAM_FUNet.ipynb` (U-Net et SAM).
5. Exécuter `localisation_des_obstacles.ipynb` (DeepLabV3+).

Tous les notebooks fixent `SEED = 42` pour la reproductibilité. Si les chemins Drive diffèrent, modifier `DATASET_PATH` ou `DATA_ROOT` en début de notebook.

---

## 8. Pistes d'amélioration

- **Protocole unifié** : même résolution, même sous-ensemble d'entraînement, même nombre d'époques et seuil optimisé pour les trois modèles.
- **Entraîner le U-Net plus longtemps** (15 époques au moins) avec early stopping.
- **Fine-tuning partiel de SAM** (derniers blocs du ViT, ou adaptateurs type LoRA) plutôt qu'un encodeur entièrement gelé.
- **Validation croisée** (k-fold par catégorie) pour obtenir des métriques plus fiables sur un si petit dataset.
- **Métriques par catégorie et par instance** (objets détectés vs manqués), plus représentatives de la sécurité routière que l'IoU global.
- **Autoencodeur** entraîné à reconstruire les scènes, l'erreur de reconstruction servant de carte d'anomalie, comme approche non supervisée complémentaire.
- **Évaluation hors distribution** sur d'autres benchmarks (Fishyscapes, Lost and Found, SegmentMeIfYouCan).
- Corriger la fonction `visualize_batch_predictions` du notebook SAM/U-Net : l'indice de ligne `i // 4` fait que plusieurs images s'écrasent sur la même ligne, seules 5 images s'affichent réellement.

---

## 9. Références

- Lis, K., Nakka, K., Fua, P., & Salzmann, M. (2019). *Detecting the Unexpected via Image Resynthesis*. ICCV.
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
- Chen, L.-C. et al. (2018). *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation* (DeepLabV3+). ECCV.
- Kirillov, A. et al. (2023). *Segment Anything*. ICCV.
- Iakubovskii, P. *Segmentation Models PyTorch*. https://github.com/qubvel/segmentation_models_pytorch

---
