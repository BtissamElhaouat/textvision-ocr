# Détection et reconnaissance de texte dans les images naturelles

> **Mise à jour des résultats :** les tableaux historiques ci-dessous correspondent aux premiers splits du projet. La comparaison indépendante la plus récente (40 images de réglage + 100 images finales disjointes, protocole CER/WER enrichi) est consignée dans [le diagnostic OCR du 9 décembre 2026](amelioration_ocr.md). Utiliser ces valeurs récentes pour la soutenance.

## Résumé

Ce projet étudie un pipeline CPU de lecture de texte de scène : prétraitement facultatif, détection de régions, OCR Tesseract et évaluation à partir des transcriptions/boîtes ICDAR 2015 Task 4.1. La baseline est MSER avec regroupement géométrique. L’analyse a identifié un chaînage de boîtes qui pouvait englober presque toute une image. Une variante MSER regroupée par lignes fixes améliore les mesures locales ; une approche par composantes connexes d’Otsu fournit une alternative légère sans modèle. Tesseract reste le moteur de reconnaissance.

Les essais montrent que le prétraitement adaptatif n’est pas bénéfique pour ces réglages. Sur le développement, Tesseract `psm 8` (mode mot) donne de meilleurs scores OCR que `psm 7` avec le détecteur MSER groupé ; le gain est confirmé sur un second holdout local. Les scores absolus restent faibles, notamment parce que de nombreuses régions ne sont pas détectées.

## 1. Problème

Le texte dans les images naturelles varie en taille, orientation, contraste, netteté et perspective. Les arrière-plans riches en motifs provoquent des propositions non textuelles. Le système doit donc séparer trois erreurs : textes manqués ou boîtes incorrectes, texte OCR incorrect sur une boîte correcte, et propositions fausses positives.

## 2. Méthodes

Le flux de traitement est : image → prétraitement optionnel → boîtes de détection → recadrages → Tesseract → annotation et JSON.

- **MSER baseline** : régions extrémales stables, filtrage de dimensions, regroupement progressif. CPU, sans entraînement.
- **MSER groupé** : même famille de régions, mais les composantes sont regroupées autour de lignes à centre fixe, dédupliquées, séparées selon les espaces et une taille minimale du groupe. Cela réduit le chaînage entre lignes.
- **Composantes connexes** : seuillage Otsu sur les deux polarités, filtrage de composants et regroupement géométrique. OpenCV CPU uniquement ; aucune donnée de poids n’est requise.
- **OCR** : Tesseract `eng`. `psm 7` suppose une ligne ; `psm 8` suppose un mot. Le crop reste l’image d’origine.
- **Prétraitement** : désactivé ou niveaux de gris, flou gaussien léger et seuil adaptatif. Le choix final a été fait sur le split de réglage.

## 3. Données et séparation

Les archives utilisateur contiennent 1 000 images et 1 000 annotations. Les noms d’origine sont conservés sous `data/icdar/images` et `data/icdar/annotations`. Les JPEG ont été décodés et les identifiants appariés. Les annotations `###` sont ignorées.

Le premier échantillon de 100 images a servi au diagnostic ; il n’est pas utilisé pour les conclusions finales. Le réglage se fait sur un sous-échantillon distinct de 50 images. Un holdout v1 distinct de 100 images compare les détecteurs avec `psm 7`. Un holdout v2 distinct de 100 images confirme le choix `psm 8`. Les listes exactes et exclusions sont dans `data/icdar/split_v1.json` et les fichiers `*100*.txt` / `tuning50.txt`.

Ces splits sont locaux et tirés du jeu d’entraînement ICDAR fourni. Ils ne constituent pas le test officiel ni une comparaison au classement ICDAR.

## 4. Évaluation locale

Les boîtes sont appariées une-à-une par IoU ≥ 0,5, par ordre décroissant d’IoU. Les quadrilatères de référence sont convertis en rectangles axis-aligned ; le protocole local ne reproduit pas l’évaluation polygonale officielle.

L’évaluateur rapporte précision/rappel/F1 de détection et deux vues OCR :

- **CER/WER end-to-end** : toute région GT non détectée reçoit une hypothèse vide et compte comme suppression.
- **CER/WER apparié** : calcul uniquement sur les régions dont la boîte a été correctement appariée ; cela isole davantage la reconnaissance mais ne mesure pas le système complet.

Les faux positifs comptent dans FP détection, mais leur texte est exclu du CER/WER. Ces métriques lexicales ne pénalisent donc pas toutes les hallucinations. Une WER peut dépasser 100 % en présence d’insertions. Les scores sont locaux, non officiels.

## 5. Résultats

### Détecteurs — holdout v1, 100 images, `psm 7`

| Méthode | GT | Propositions | TP / FP / FN | Précision | Rappel | F1 | CER | WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MSER baseline | 454 | 640 | 20 / 620 / 434 | 3,12 % | 4,41 % | 3,66 % | 97,68 % | 101,31 % |
| MSER groupé | 454 | 670 | 71 / 599 / 383 | 10,60 % | 15,64 % | 12,63 % | 92,62 % | 96,51 % |
| Composantes connexes | 454 | 717 | 28 / 689 / 426 | 3,91 % | 6,17 % | 4,78 % | 97,76 % | 99,13 % |

### PSM — holdout v2, 100 images

| Méthode | TP / FP / FN | Précision | Rappel | F1 | CER end-to-end | WER end-to-end | CER apparié | WER apparié |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline, PSM 7 | 23 / 714 / 358 | 3,12 % | 6,04 % | 4,11 % | 97,45 % | 98,96 % | 52,73 % | 82,61 % |
| MSER groupé, PSM 7 | 58 / 472 / 323 | 10,94 % | 15,22 % | 12,73 % | 91,82 % | 95,56 % | 42,01 % | 71,19 % |
| MSER groupé, PSM 8 | 58 / 472 / 323 | 10,94 % | 15,22 % | 12,73 % | 91,28 % | 95,30 % | 38,19 % | 69,49 % |

Sur `img_800.jpg`, la baseline renvoie une boîte géante vide, tandis que MSER groupé isole plusieurs mots du panneau. Des erreurs persistent sur logos, textes inclinés et symboles. Les annotations de méthode sont dans `outputs/final_comparison/` et `outputs/final_v2/`.

## 6. Conclusion

La meilleure configuration mesurée est MSER groupé avec Tesseract `psm 8`, sans prétraitement. Elle améliore la détection et l’OCR face à la baseline sur les splits locaux. Sa précision reste limitée : sur le holdout v2 elle manque encore 323 des 381 régions et produit 472 faux positifs. Le système est une baseline pédagogique explicable, pas une solution robuste de production ni un score officiel ICDAR.

Les prochaines extensions pertinentes sont un détecteur orienté scène entraîné/pré-entraîné (par exemple EAST) avec son poids versionné, le redressement des textes inclinés, puis l’évaluation polygonale officielle et un jeu de test indépendant. Toute nouvelle méthode doit garder un split de comparaison intact.

## 7. Reproduction et environnement

## 8. Évaluation complémentaire sur un holdout indépendant

Une nouvelle partition a été figée après exclusion des identifiants trouvés dans les anciens splits et rapports : 40 images de réglage et 100 images de comparaison finale disjointes. Elle est décrite dans `data/icdar/split_ocr_quality_v1.json`.

Sur le holdout final (100 images, 488 zones annotées, IoU locale 0,5), MSER groupé obtient P/R/F1 = 10,88/14,75/12,52 % (72 TP, 590 FP, 416 FN). Les composantes connexes obtiennent 8,77/11,68/10,02 %. Tesseract page PSM 11 obtient 11,75/7,58/9,22 % : plus de précision, moins de rappel, et 278 FP contre 590 pour MSER groupé. La méthode page ne reconnaît que 37 régions appariées ; le CER/WER apparié correspondant ne doit donc pas être interprété comme une mesure globale.

Le nouveau script d’évaluation conserve le CER/WER historique, qui inclut les omissions mais exclut le texte des faux positifs, et ajoute `cer_with_fp`/`wer_with_fp` où les transcriptions des fausses boîtes deviennent des insertions. Les régions ICDAR `###` sont conservées comme zones d’ignore ; les prédictions non appariées dont au moins la moitié de la surface recouvre un rectangle `###` sont exclues des faux positifs. Cette règle par rectangles demeure une approximation locale, non officielle. Le détail des exemples, de tous les scores et des limites se trouve dans [amelioration_ocr.md](amelioration_ocr.md).

Environnement utilisé : Python 3.14.7, OpenCV 5.1.0, pytesseract 0.3.13, Tesseract 5.4.0 (`eng`). Voir `README.md` pour l’installation. Commande de la configuration recommandée :

```powershell
.\.venv\Scripts\python.exe -m textocr.cli --image data\real\street_signs.jpg --out outputs\recommended --preprocess none --detector mser_grouped --psm 8
```

Les tests unitaires s’exécutent avec :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
