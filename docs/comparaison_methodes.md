# Analyse d’erreurs et comparaison des détecteurs

> Les résultats de cette page sont ceux des premières évaluations et restent conservés comme historique. Pour les chiffres les plus récents, issus du split neuf `split_ocr_quality_v1.json`, voir [le diagnostic et le holdout final](amelioration_ocr.md).

## Diagnostic de la baseline existante

L’analyse porte sur les prédictions et annotations du précédent échantillon exploratoire de 100 images, désormais exclu du holdout final. Le code baseline filtre des régions MSER pour former des caractères (`h ≥ 8`, ratio largeur/hauteur ≤ 1,5), puis les regroupe en agrandissant une boîte de groupe à chaque ajout. Le prochain candidat est comparé au rectangle déjà agrandi. Ce chaînage transitif permet à une chaîne de régions bruitées de relier plusieurs lignes jusqu’à englober une grande partie de l’image ; aucune limite de taille n’est appliquée à la boîte finale.

Sur cet ancien échantillon, 109/632 boîtes sans prétraitement (17,2 %) et 128/417 avec seuillage adaptatif (30,7 %) dépassaient 600 px de large, 250 px de haut ou 200 000 px². Tesseract retournait une chaîne vide dans 42,2 % et 52,3 % des propositions respectivement. L’inspection montre aussi des propositions isolées autour d’un symbole, de reflets ou de caractères partiels, et des mots manqués lorsque le texte est incliné, flou ou de petite taille. Exemples annotés : [img_11 baseline](../outputs/icdar_sample100/img_11_none_annotated.jpg) et [img_1 baseline](../outputs/icdar_sample100/img_1_none_annotated.jpg).

## Méthodes comparées

- **`mser_baseline`** : implémentation initiale, inchangée et conservée comme référence.
- **`mser_grouped`** : même MSER CPU, filtrage des composantes trop larges/hautes et dupliquées, regroupement par ligne autour d’un centre vertical fixe, séparation des groupes aux grands espaces et au moins trois composantes par proposition. Cela évite le chaînage entre lignes qui créait les boîtes géantes.
- **`connected_components`** : alternative CPU sans modèle appris. Seuil d’Otsu sur les deux polarités (texte sombre/clair), composantes connexes, filtrage géométrique puis regroupement identique par ligne. Elle n’ajoute aucune dépendance Python ni aucun poids ; elle reste sensible aux ombres, reflets, textures, orientation et au choix du seuil.

Tesseract `eng`, `psm 7`, aire MSER 60–12000 et règle d’appariement sont identiques pour toutes les méthodes. Le code source garde ces choix sélectionnables via `--detector`. Aucun modèle EAST n’a été téléchargé : il faudrait au minimum le fichier de poids EAST à fournir et son coût CPU serait à mesurer ; OpenCV DNN suffirait côté dépendance Python.

## Séparation réglage / comparaison finale

Les prédictions des 100 images exploratoires initiales ne servent pas au score final. Les listes sont figées dans `data/icdar/split_v1.json`, avec les ID exécutables dans `tuning50.txt` et `holdout100.txt`. Le split de réglage comprend un sous-échantillon uniformément réparti de 50 images (212 régions annotées). Les 48 images du premier essai MSER interrompu dont les propositions avaient été observées ont été affectées au développement. Le holdout final de 100 images a été sélectionné parmi les IDs restants et exclut les vues exploratoires/réglages.

Sur les 50 images de réglage, le seuil adaptatif était moins bon en F1 pour chacune des trois méthodes ; le protocole final utilise donc **aucun prétraitement** pour toutes. Le seuil de décision et les méthodes sont ensuite gelés. Le holdout final n’a pas servi à ajuster les paramètres.

| Détecteur | Prétraitement | GT | Propositions | TP / FP / FN | Précision | Rappel | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| MSER baseline | Aucun | 212 | 367 | 22 / 345 / 190 | 5,99 % | 10,38 % | 7,60 % |
| MSER baseline | Adaptatif | 212 | 210 | 13 / 197 / 199 | 6,19 % | 6,13 % | 6,16 % |
| MSER groupé | Aucun | 212 | 350 | 39 / 311 / 173 | 11,14 % | 18,40 % | 13,88 % |
| MSER groupé | Adaptatif | 212 | 350 | 19 / 331 / 193 | 5,43 % | 8,96 % | 6,76 % |
| Composantes connexes | Aucun | 212 | 382 | 25 / 357 / 187 | 6,54 % | 11,79 % | 8,42 % |
| Composantes connexes | Adaptatif | 212 | 1 266 | 23 / 1 243 / 189 | 1,82 % | 10,85 % | 3,11 % |

Le regroupement MSER corrigé a le meilleur F1 sur le réglage. Le détecteur par composantes connexes n’améliore que légèrement la baseline et explose en faux positifs avec le seuillage adaptatif.

## Comparaison finale sur le holdout

Les trois détecteurs ont été exécutés sur les mêmes 100 images et sans prétraitement, avec Tesseract activé. Les mesures sont micro-agrégées sur 454 annotations ; IoU rectangulaire ≥ 0,5.

| Détecteur | Propositions | TP / FP / FN | Précision | Rappel | F1 | CER | WER |
|---|---:|---:|---:|---:|---:|---:|---:|
| MSER baseline | 640 | 20 / 620 / 434 | 3,12 % | 4,41 % | 3,66 % | 97,68 % | 101,31 % |
| MSER groupé | 670 | 71 / 599 / 383 | 10,60 % | 15,64 % | 12,63 % | 92,62 % | 96,51 % |
| Composantes connexes | 717 | 28 / 689 / 426 | 3,91 % | 6,17 % | 4,78 % | 97,76 % | 99,13 % |

Le regroupement MSER obtient trois fois plus de vrais positifs que la baseline et améliore précision, rappel, F1, CER et WER sur ce holdout. Malgré ce gain, 383/454 régions restent manquées et 599 propositions sont fausses : la méthode ne devient pas robuste pour autant. L’alternative par composantes connexes ne dépasse pas la baseline de manière utile sur le holdout ; elle est conservée comme comparaison, pas comme méthode recommandée.

## Validation OCR `psm 7` / `psm 8` sur un second holdout

Comme l’ancienne comparaison utilisait partout `psm 7`, j’ai testé le mode segmentation `psm 8` (un mot) sur les mêmes boîtes, d’abord sur les 50 images de réglage, puis sur un **nouveau holdout disjoint de 100 images**. `data/icdar/holdout100_ocr_v2.txt` exclut les IDs exploratoires, de réglage, partiellement analysés et le premier holdout. Le détecteur groupé, le prétraitement désactivé, les recadrages et le seuil de matching sont identiques ; seul le `psm` change.

| Split / métrique | `psm 7` | `psm 8` |
|---|---:|---:|
| Réglage 50 — CER end-to-end | 87,87 % | 87,52 % |
| Réglage 50 — WER end-to-end | 95,00 % | 95,00 % |
| Réglage 50 — CER des régions appariées | 42,98 % | 41,32 % |
| Réglage 50 — WER des régions appariées | 75,56 % | 75,56 % |
| Holdout v2 100 — CER end-to-end | 91,82 % | 91,28 % |
| Holdout v2 100 — WER end-to-end | 95,56 % | 95,30 % |
| Holdout v2 100 — CER des régions appariées | 42,01 % | 38,19 % |
| Holdout v2 100 — WER des régions appariées | 71,19 % | 69,49 % |

Les métriques de détection sont identiques entre les deux PSM (58 TP, 472 FP, 323 FN sur v2). Le mode 8 donne un gain OCR modeste mais cohérent sur les régions appariées et sur le CER/WER end-to-end ; je le recommande pour `mser_grouped`. Les valeurs restent faibles en end-to-end à cause des boîtes manquées, et ce résultat local ne vaut pas un score officiel ICDAR.

Sur `img_800.jpg`, l’image contient 12 régions annotées. La baseline ne produit qu’une boîte géante vide ; MSER groupé retrouve 6 régions à IoU ≥ 0,5 ; les composantes connexes en retrouvent 7 mais ajoutent beaucoup de zones fausses. Voir les trois [résultats baseline](../outputs/final_comparison/mser_baseline/img_800_mser_baseline_none_annotated.jpg), [MSER groupé](../outputs/final_comparison/mser_grouped/img_800_mser_grouped_none_annotated.jpg) et [composantes connexes](../outputs/final_comparison/connected_components/img_800_connected_components_none_annotated.jpg). Ce cas illustre le gain et les erreurs persistantes ; il ne résume pas tout le jeu.

## CER/WER : définition locale et limites

1. Les boîtes sont appariées une-à-une par ordre d’IoU décroissant avec seuil ≥ 0,5. Ce TP concerne uniquement la localisation : un texte OCR erroné peut quand même être un TP de détection.
2. Pour chaque annotation appariée, la transcription Tesseract du crop prédit est comparée à la transcription de référence après casse ignorée et espaces consécutifs normalisés. La ponctuation reste comptée.
3. Une annotation sans boîte appariée reçoit une hypothèse vide : elle ajoute des suppressions au CER et au WER, au lieu d’être omise du score.
4. Une boîte fausse positive non appariée compte dans FP de détection, **mais son texte n’est pas ajouté au CER/WER**. Les CER/WER ne pénalisent donc pas toutes les hallucinations de texte et ne sont pas un score end-to-end officiel. WER peut dépasser 100 % si une région appariée produit des insertions en plus des erreurs.
5. CER est la somme des distances d’édition caractère sur la somme des caractères de référence ; WER applique la distance d’édition aux séquences de mots. Les mesures OCR sont end-to-end du point de vue des omissions, mais calculées par instance GT.

Les annotations ICDAR sont des quadrilatères mais le script les approxime par leur rectangle englobant axis-aligned, contrairement aux protocoles polygonaux officiels. Les métriques ne sont **pas** des scores officiels ICDAR. Les 1 000 images disponibles sont le train officiel ; ce split est un protocole local de développement/holdout sur cette archive, sans prétention de classement ou de généralisation externe.

## Fichiers reproductibles

- `outputs/tuning/<detector>/evaluation.json` : mesures de réglage, détection seule (CER/WER indisponibles).
- `outputs/final_comparison/<detector>/evaluation.json` : comparaison holdout avec reconnaissance.
- `outputs/ocr_tuning/psm7/evaluation.json` et `psm8/evaluation.json` : ablation OCR sur réglage.
- `outputs/final_v2/mser_grouped_psm7/evaluation.json` et `mser_grouped_psm8/evaluation.json` : validation PSM sur le holdout v2.
- Les JPEG annotés de ces dossiers servent à examiner les erreurs visuellement.
