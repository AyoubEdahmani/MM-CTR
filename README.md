# MM-CTR Challenge (WWW 2025 EReL@MIR) 

Prédiction de clics multimodale (CTR) sur le jeu de données **MicroLens_1M_x2**.

Un seul modèle neuronal, entraîné de bout en bout, avec les embeddings d'items 128d d'origine laissés intacts.

**Auteur :** Ayoub EDAHMANI - Faculté des Sciences Dhar El Mahraz (FSDM), Université Sidi Mohamed Ben Abdellah, Fès

**Utilisateur Codabench :** aeb49

**Compétition :** https://www.codabench.org/competitions/5372/

## 🎥 Vidéo de présentation du projet

[▶️ Regarder la vidéo explicative du projet MM-CTR](https://drive.google.com/file/d/1_SzABuuPguH9T4tKQqE70oHSDw1Q8byD/view?usp=drive_link)

Cette vidéo présente l'architecture du modèle multimodal, le pipeline d'entraînement, les différentes expériences réalisées ainsi que les résultats obtenus dans la compétition.

## Résumé graphique

![Pipeline de bout en bout](figures/graphical_abstract.png)

## Résultats

| Modèle | AUC validation | AUC classement Codabench |
|---|---|---|
| Baseline DIN (E1) | 0.7506 | - |
| **Transformer + attention DIN + DCNv2 (E15, modèle final)** | **0.777** | **0.7770** |

Les 20 expériences sont listées dans `recap_experiences.csv`.

## Modèle

- **Entrées :** `item_id` (embedding appris), `item_tags`, `item_emb_d128` d'origine (gelé), `likes_level`, `views_level` et l'historique de 50 items `hist_seq`.
- **Encodeur d'historique :** Transformer à 2 couches, avec embeddings de position et masque de padding.
- **Attention sur l'item cible :** attention de type DIN entre l'item cible et l'historique.
- **Interactions de features :** DCNv2 (3 couches de croisement) en parallèle d'un MLP.
- **Entraînement :** perte BCE, AdamW, OneCycle (lr 2e-3), précision mixte (AMP), 4 époques, meilleur checkpoint choisi sur l'AUC de validation (le jeu de test n'est jamais utilisé pour choisir).
- **Pipeline de données :** tout le jeu de données est conservé sur le GPU (pas de goulot d'étranglement DataLoader).

## Principaux enseignements

1. `user_id` n'est pas utilisé : les utilisateurs de validation et de test n'apparaissent jamais dans le train (0 % de recouvrement).
2. L'embedding de l'`item_id` porte un vrai signal : le réduire (16 ou 4 dimensions) fait perdre environ 0.013 d'AUC ; le dropout sur l'ID dégrade aussi les résultats.
3. Un Transformer sur l'historique aide (+0.008 d'AUC par rapport à DIN) ; l'attention multi-têtes vers la cible n'aide pas. DCNv2 apporte environ +0.006.
4. Le taux d'apprentissage est l'hyperparamètre le plus sensible (5e-4 : 0.7547 ; 2e-3 : 0.7766).
5. Remarque sur les données : dans le train, chaque groupe de 5 lignes (même utilisateur et même timestamp) contient exactement un positif, toujours en première position. Cet ordre n'est **pas** exploité : les lignes sont mélangées et scorées indépendamment.

## Annexe : features temporelles (hors résultat officiel)

Une expérience supplémentaire ajoute des écarts temporels (en tranches logarithmiques) entre chaque item de l'historique et la cible (`hist_seq_ts`, `timestamp`). Elle atteint 0.8482 d'AUC en validation, mais nous n'avons pas pu confirmer que ces colonnes sont autorisées comme entrées dans la Task 2.

Ce modèle est donc présenté **uniquement à titre d'analyse** ; la soumission officielle ne l'utilise pas.

## Reproduire les résultats

1. Importer `MicroLens_1M_x2` comme dataset Kaggle (il n'est pas inclus dans ce dépôt).
2. Ouvrir `MMCTR_Task2.ipynb` sur Kaggle avec un GPU, et adapter le chemin du dataset dans la cellule 02 si besoin.
3. Exécuter toutes les cellules (environ 30 min pour le modèle principal, +12 min pour l'annexe).

Les résultats varient d'environ ±0.001 entre deux exécutions (non-déterminisme du GPU).

Le notebook génère `submission/prediction.csv` (colonnes `ID` et `Task1&2`).

## Respect des règles

Un seul modèle neuronal, sans ensemble ni modèles d'arbres, sans données externes, sans modèle pré-entraîné utilisé pour le CTR, embeddings d'origine non modifiés, validation utilisée uniquement pour la sélection du modèle.

## Licence

MIT
