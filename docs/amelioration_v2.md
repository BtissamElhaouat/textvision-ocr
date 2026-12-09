# Amélioration v2 — méthode hybride (vote multi-lectures + MSER vérifié)

Date : 9 décembre 2026. Tous les chiffres sont des **mesures locales** sur des images du jeu d’**entraînement** ICDAR 2015 Task 4.1, avec des rectangles englobants et un appariement IoU ≥ 0,5. Ce **ne sont pas des scores officiels ICDAR** (le protocole officiel est polygonal et porte sur le jeu de test du challenge).

Les résultats antérieurs (baseline MSER 4,75 %, MSER groupé 12,52 %, composantes connexes 10,02 %, Tesseract page PSM 11 9,22 % sur `quality_holdout100`) sont conservés tels quels dans `outputs/ocr_improvement/final_holdout100/` et dans `docs/amelioration_ocr.md`. La baseline `mser_baseline`, MSER groupé, les composantes connexes, Tesseract page et l’ancien mode automatique (renommé « Automatique v1 ») restent disponibles et inchangés.

## 1. Problème visé

- Le mode automatique v1 choisit **une seule** sortie Tesseract parmi 4 (eng/fra × PSM 6/11). Un mot halluciné sur un pictogramme, un drapeau ou une texture n’apparaît souvent que dans une lecture, mais rien ne le vérifie.
- Tesseract sur page entière manque beaucoup de petits mots de scène que MSER groupé localise, alors que MSER groupé produit beaucoup de fausses boîtes (548 FP sur le test v2).

## 2. Méthode `hybrid` (fichier `textocr/hybrid.py`)

1. **Six lectures Tesseract de la page** : échelles 1× et 2× × (eng PSM 6, eng PSM 11, fra PSM 11). Mots de confiance ≥ 60, hauteur ≥ 8 px dans l’image lue, symboles seuls exclus.
2. **Vote** : les mots qui se recouvrent (IoU ≥ 0,5) sont regroupés ; un mot est gardé seulement si **au moins deux lectures différentes** donnent le **même texte** (casse et accents ignorés pour l’accord). Parmi les graphies données par ≥ 2 lectures, on affiche celle qui a le plus d’accents (le modèle anglais lit « Ecole » et « déja », le modèle français « École » et « déjà »).
3. **Boîtes MSER groupé vérifiées** : chaque boîte MSER groupé est relue par Tesseract (eng, PSM 8) et gardée si confiance ≥ 60 et au moins 3 caractères alphanumériques.
4. **Fusion** : une boîte MSER est ajoutée si IoU < 0,3 avec les mots retenus et si moins de 50 % de sa surface est dans un mot retenu ; un mot contenu à ≥ 50 % dans un mot plus long qui contient son texte (« KET » dans « MARKET ») est supprimé ; tri ligne par ligne puis de gauche à droite.

CPU uniquement, aucune nouvelle dépendance ni poids appris. Coût : ≈ 8 s pour une image 1280×720 sur le PC du projet (4 cœurs), contre ≈ 5 s pour le mode automatique v1.

## 3. Protocole validation / test

`data/icdar/split_v2_validation_test.json` (graine 20261210) : 415 identifiants **jamais utilisés** auparavant (absents de tous les fichiers de split et de toutes les sorties JSON existantes) ont été mélangés ; les 60 premiers forment la **validation** (`v2_validation60.txt`), les 100 suivants le **test** (`v2_test100.txt`). Les deux listes sont disjointes entre elles et de tous les anciens lots.

- Toutes les variantes et tous les seuils ont été choisis **sur la validation uniquement** (analyse hors ligne d’un cache des sorties Tesseract, puis vérification avec le vrai code via `textocr.batch`).
- Variantes essayées sur la validation : page eng/fra × PSM 6/11 × 1×/2× seules ; MSER/composantes connexes vérifiées par OCR (confiance 40–80, 1–3 caractères) ; vote entre 8 ou 6 lectures (confiance 0–70, accord 2–4 lectures, avec ou sans accord de texte) ; unions avec MSER vérifié.
- Trois ajustements ont été faits après des contrôles **hors ICDAR** et avant l’exécution du test : (a) l’accord insensible aux accents et le choix de la graphie accentuée, car le contrôle synthétique français perdait ses accents ; (b) l’ordre de lecture par lignes ; (c) les deux règles anti-fragment, motivées par `data/real/street_signs.jpg`. (a) change 1 FP sur la validation ; (b) et (c) n’ont rien changé à TP/FP/FN en validation. Comme elle a servi à motiver (c), la photo `street_signs.jpg` n’est plus une preuve indépendante.
- Le test a ensuite été exécuté **une seule fois** avec la version finale, sans modification ultérieure de la méthode.

## 4. Résultats

### Validation (60 images, 251 zones évaluées)

| Méthode | Boîtes | TP / FP / FN | Précision | Rappel | F1 | CER / WER | CER / WER + FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| auto v1 | 171 | 33 / 138 / 218 | 19,30 % | 13,15 % | 15,64 % | 86,21 / 90,55 % | 104,57 / 144,88 % |
| hybride v2 | 103 | 41 / 62 / 210 | 39,81 % | 16,33 % | **23,16 %** | 84,00 / 87,40 % | 94,57 / 112,60 % |

### Test v2 (100 images jamais vues, 470 zones évaluées)

| Méthode | Boîtes | TP / FP / FN | Précision | Rappel | F1 | CER / WER | CER / WER + FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| MSER baseline | 761 | 38 / 723 / 432 | 4,99 % | 8,09 % | 6,17 % | 94,59 / 98,53 % | 151,61 / 254,95 % |
| MSER groupé | 613 | 65 / 548 / 405 | 10,60 % | 13,83 % | 12,00 % | 91,37 / 97,26 % | 139,44 / 218,32 % |
| Composantes connexes | 618 | 35 / 583 / 435 | 5,66 % | 7,45 % | 6,43 % | 94,79 / 96,63 % | 139,32 / 220,63 % |
| Tesseract page PSM 11 | 266 | 25 / 241 / 445 | 9,40 % | 5,32 % | 6,79 % | 94,94 / 96,63 % | 110,54 / 147,37 % |
| auto v1 | 267 | 42 / 225 / 428 | 15,73 % | 8,94 % | 11,40 % | 91,60 / 93,47 % | 109,02 / 140,84 % |
| **hybride v2** | 141 | 54 / 87 / 416 | **38,30 %** | 11,49 % | **17,68 %** | **89,15 / 92,00 %** | **97,78 / 110,95 %** |

Bootstrap apparié sur les images du test (2 000 tirages, graine 0), IC à 95 % du gain de F1 de l’hybride : **+2,73 à +10,47 points** contre auto v1, **+0,92 à +10,87 points** contre MSER groupé. Sur 100 images, l’ampleur exacte du gain reste donc incertaine.

### Ancien holdout `quality_holdout100` (100 images, 488 zones évaluées)

Ce lot a servi de test aux travaux précédents ; il n’a pas servi à régler la v2. Les lignes MSER et Tesseract page reprennent les résultats déjà enregistrés dans `outputs/ocr_improvement/final_holdout100/` ; auto v1 et l’hybride ont été mesurés ici pour la première fois.

| Méthode | Boîtes | TP / FP / FN | Précision | Rappel | F1 | CER / WER | CER / WER + FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| MSER baseline (enregistré) | 734 | 29 / 705 / 459 | 3,95 % | 5,94 % | 4,75 % | 96,66 / 98,78 % | 156,14 / 255,71 % |
| MSER groupé (enregistré) | 662 | 72 / 590 / 416 | 10,88 % | 14,75 % | 12,52 % | 90,18 / 95,10 % | 144,49 / 223,67 % |
| Composantes connexes (enregistré) | 650 | 57 / 593 / 431 | 8,77 % | 11,68 % | 10,02 % | 92,96 / 96,33 % | 141,15 / 221,22 % |
| Tesseract page PSM 11 (enregistré) | 315 | 37 / 278 / 451 | 11,75 % | 7,58 % | 9,22 % | 93,80 / 93,88 % | 111,25 / 150,61 % |
| auto v1 | 305 | 54 / 251 / 434 | 17,70 % | 11,07 % | 13,62 % | 89,86 / 91,22 % | 108,51 / 142,45 % |
| **hybride v2** | 169 | 75 / 94 / 413 | **44,38 %** | **15,37 %** | **22,83 %** | **87,24 / 89,39 %** | **95,55 / 109,39 %** |

IC bootstrap à 95 % du gain de F1 : +5,15 à +13,35 points contre auto v1, +5,42 à +15,32 points contre MSER groupé (résultats enregistrés).

## 5. Ce que ces chiffres ne montrent pas

- Le rappel reste faible : **l’hybride manque environ 89 % des mots annotés** du test (416 FN sur 470). CER/WER restent proches de 90 %, car les mots manqués comptent comme suppressions. L’OCR **n’est pas fiable** pour une transcription complète de scènes réelles.
- Le rappel de l’hybride (11,5 %) est inférieur à celui de MSER groupé (13,8 %) : le gain de F1 vient surtout de la précision.
- Les images ICDAR sont toutes en 1280×720. La branche « grande image » (> 1 600 px, échelle 2× plafonnée ou vue réduite à 0,6×) **n’a pas été mesurée**, et MSER garde des seuils de surface pensés pour cette résolution.
- Les échecs signalés sur des photos réelles (texte calligraphié « The writing is on the wall », « live in the moment », bulles « Hello! / Hola! », ordinateur avec drapeaux) **n’ont pas pu être rejoués** : ces images sont supprimées après chaque analyse web et ne sont pas dans le projet. Le vote est conçu pour rejeter les lectures instables comme « NO » sur un drapeau (test unitaire `test_word_read_by_a_single_pass_is_rejected`), mais un faux mot lu de façon identique par deux lectures sera gardé. Le texte manuscrit ou calligraphié reste hors de portée de Tesseract ; le vote peut aussi **retirer** de vrais mots courts lus par une seule lecture. Le modèle espagnol `spa` n’est pas installé.
- La confiance Tesseract affichée n’est pas une probabilité de justesse.

## 6. Reproduire

```powershell
cd C:\Users\Pc\Desktop\Computer_Vision
.\evaluer_v2.bat validation   # auto v1 et hybride sur les 60 images de validation
.\evaluer_v2.bat test         # 6 méthodes sur les 100 images de test v2
.\evaluer_v2.bat holdout      # auto v1 et hybride sur l'ancien holdout quality_holdout100
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Commande unitaire équivalente pour l’hybride :

```powershell
.\.venv\Scripts\python.exe -m textocr.batch --images data\icdar\images --id-list data\icdar\v2_test100.txt --out outputs\v2_test100\hybrid --detector hybrid --preprocess none --lang auto --psm auto --workers 4
.\.venv\Scripts\python.exe -m textocr.evaluate --images data\icdar\images --ground-truth data\icdar\annotations --id-list data\icdar\v2_test100.txt --results outputs\v2_test100\hybrid --out outputs\v2_test100\hybrid_evaluation_local.json --iou 0.5
```

Durée observée sur le PC du projet (4 processus, avec d’autres calculs en parallèle) : environ 26 min pour `evaluer_v2.bat test` (dont ≈ 9 min pour l’hybride et ≈ 11 min pour auto v1), puis 17 min pour `evaluer_v2.bat holdout`. Sorties : `outputs/v2_validation60/`, `outputs/v2_test100/`, `outputs/v2_quality_holdout100/`.
