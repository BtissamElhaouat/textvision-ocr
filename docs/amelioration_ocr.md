# Diagnostic et amélioration OCR — 9 décembre 2026

## Résumé

La baseline MSER et le moteur Tesseract ont été conservés. Le diagnostic a montré que le mode adaptatif était appliqué aux pixels du détecteur, puis les composantes connexes effectuaient un nouveau seuillage. Sur de petites inscriptions, cela fragmentait les propositions. Les boîtes étaient ensuite lues sans agrandissement, et seul le modèle anglais était installé.

Le pipeline OpenCV détecte maintenant sur l’image originale ; le prétraitement adaptatif, lorsqu’il est choisi, porte sur le recadrage remis à Tesseract. Une quatrième méthode optionnelle, `tesseract_page`, exploite les boîtes et le texte fournis par Tesseract sur l’image entière. Les modèles `eng` et `fra` sont disponibles localement. Pour l’évaluation ICDAR, MSER groupé sans prétraitement garde le meilleur F1 de détection sur le holdout final. Le parcours par défaut de l’interface est désormais un mode automatique séparé ; ses résultats ne sont pas inclus dans ce tableau ICDAR.

## Diagnostic des deux exemples

### `OFAASOFA.jpeg`

L’image originale est présente dans `C:\Users\Pc\Downloads\OFAASOFA.jpeg`. Une copie de travail pour les essais web est conservée sous `data\analysis_samples\OFAASOFA.jpeg`. Elle montre notamment « ORACLE », « Foundations », « Associate », « Oracle Fusion AI Agent Studio » et « Rel 1 ».

- Réglage rapporté dans l’interface : composantes connexes + adaptatif, 2 boîtes, « Foundat » et « ate », confiances 90 et 96. La coupure est une erreur de localisation/regroupement : la boîte s’arrête au milieu de plusieurs mots. Une confiance élevée ne certifie pas que la transcription est complète.
- Reproduction avant correction, MSER groupé sans prétraitement : 3 boîtes, dont « Foundations » mais aussi des fragments (« LAC », « Asso »).
- Après, Tesseract page entière, anglais, PSM 11 : 7 mots sont fournis : `ORACLE`, `Foundations`, `Associate`, `Oracle`, `Fusion`, `Al`, `Agent`. Les mots « Certified », « Studio » et « Rel 1 » restent manqués ; `AI` est lu `Al`.
- L’image annotée et le JSON sont dans [`outputs/ocr_improvement/verified_examples/oracle`](../outputs/ocr_improvement/verified_examples/oracle/).

### `comment-ajouter-du-texte-sur-une-photo.jpg`

Ce fichier n’a pas été trouvé dans le projet ni sous Téléchargements. Pour l’ajouter à l’analyse, joins-le dans la conversation ou copie-le dans `data\analysis_samples\comment-ajouter-du-texte-sur-une-photo.jpg`. Il n’a pas été inclus dans les scores ICDAR.

## Contrôles reproductibles

| Image | Référence connue | Réglage avant | Résultat avant | Vérification après |
|---|---|---|---|---|
| `data/demo/demo_sign.png` | `HELLO TEXT` | MSER groupé, adaptatif, PSM 8 | 1 zone, `HELLO T` | MSER groupé, sans prétraitement, PSM 8 : 2 zones, `HELLO` et `TEXT` ; page entière PSM 11 lit aussi les deux mots. |
| `data/ocr_quality_samples/multiline_text.png` | `TEXT DETECTION` / `SECOND LINE` | MSER groupé, sans prétraitement, PSM 8 | 4 zones-mots, tous les mots attendus reconnus | Page entière PSM 6 : `TEXT`, `DETECTION`, `SECOND`, `LINE`, tous reconnus. |
| `data/ocr_quality_samples/french_accents.png` | `École française déjà vue` | Tesseract `eng`, page PSM 6 | `Ecole francaise déjà vue`, accents de `École` et `française` absents | Tesseract `fra`, page PSM 6 : les quatre mots et leurs accents sont reconnus. |
| `OFAASOFA.jpeg` | Texte du badge Oracle décrit plus haut | Composantes connexes + adaptatif, PSM 8 | `Foundat`, `ate` | Tesseract page PSM 11 fournit 7 mots, mais manque encore des petits éléments et confond `AI`/`Al`. |
| `data/ocr_quality_samples/no_text.png` | Aucun texte | Détecteurs OpenCV et Tesseract page | 0 boîte sur le contrôle géométrique | 0 boîte ; le test Flask affiche le message « aucune zone ». Cela ne mesure pas le taux de faux positifs sur tous les arrière-plans possibles. |

Ces images synthétiques sont des contrôles fonctionnels, pas un jeu d’évaluation statistique. Les annotations ICDAR ci-dessous servent à comparer les méthodes sur des scènes réelles.

## Séparation réglage/test

`data/icdar/split_ocr_quality_v1.json` décrit une nouvelle partition tirée des 1 000 images disponibles. Les images trouvées dans les splits antérieurs et dans les anciens rapports JSON ont été exclues. Les 40 images `tuning_ids` servent au choix des réglages ; les 100 `final_holdout_ids` n’ont pas servi à ce choix. Les deux listes sont disjointes. Les commandes utilisent `quality_tuning40.txt` et `quality_holdout100.txt`.

Les réglages figés après le lot de 40 images sont : MSER groupé / `eng` / PSM 8 / sans prétraitement comme défaut, et Tesseract page / `eng` / PSM 11 / confiance minimale 60 / hauteur minimale de boîte 8 pixels comme méthode optionnelle. Le seuil de confiance est un filtre de propositions sélectionné sur le lot de réglage ; ce n’est pas une probabilité de justesse.

## Réglage observé sur 40 images

IoU locale = 0,5 ; 158 zones annotées. La colonne CER/WER classique compte les omissions et les erreurs dans les boîtes appariées, mais omet le texte des fausses boîtes. `CER/WER + FP` ajoute le texte de chaque fausse boîte non ignorée comme insertion. Tous ces nombres sont locaux.

| Méthode | Boîtes évaluées | TP / FP / FN | Précision | Rappel | F1 | CER / WER | CER / WER + FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| MSER baseline | 288 | 12 / 276 / 146 | 4,17 % | 7,59 % | 5,38 % | 95,80 / 100,63 % | 163,21 / 283,54 % |
| MSER groupé | 263 | 23 / 240 / 135 | 8,75 % | 14,56 % | 10,93 % | 90,00 / 93,04 % | 152,96 / 249,37 % |
| Composantes connexes | 302 | 18 / 284 / 140 | 5,96 % | 11,39 % | 7,83 % | 91,11 / 91,14 % | 160,00 / 273,42 % |
| Tesseract page PSM 11 | 134 | 15 / 119 / 143 | 11,19 % | 9,49 % | 10,27 % | 92,10 / 92,41 % | 115,19 / 167,72 % |

Sur ce lot, le prétraitement adaptatif des recadrages MSER groupés a donné CER/WER 90,37/95,57 %, contre 90,00/93,04 % sans prétraitement : il n’a pas été retenu par défaut. Le redimensionnement 2× a changé le texte sur 33 des 40 images et n’a pas réduit les CER/WER agrégés ; il n’est pas activé dans l’application. Les fichiers détaillés sont dans [`outputs/ocr_improvement/after/tuning`](../outputs/ocr_improvement/after/tuning/).

## Comparaison finale locale sur 100 images

Même lot final, même IoU 0,5, même évaluateur. Le jeu est le split d’entraînement ICDAR 2015 fourni au projet ; ce n’est ni le test officiel ni un score officiel ICDAR. Il contient 488 régions évaluées après exclusion des textes `###`.

| Méthode | Boîtes évaluées | TP / FP / FN | Précision | Rappel | F1 | CER / WER | CER / WER apparié | CER / WER + FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MSER baseline | 734 | 29 / 705 / 459 | 3,95 % | 5,94 % | 4,75 % | 96,66 / 98,78 % | 46,50 / 79,31 % | 156,14 / 255,71 % |
| MSER groupé | 662 | 72 / 590 / 416 | 10,88 % | 14,75 % | **12,52 %** | 90,18 / 95,10 % | 33,60 / 66,67 % | 144,49 / 223,67 % |
| Composantes connexes | 650 | 57 / 593 / 431 | 8,77 % | 11,68 % | 10,02 % | 92,96 / 96,33 % | 36,33 / 68,42 % | 141,15 / 221,22 % |
| Tesseract page PSM 11 | 315 | 37 / 278 / 451 | **11,75 %** | 7,58 % | 9,22 % | 93,80 / 93,88 % | 4,88 / 18,92 % | **111,25 / 150,61 %** |

MSER groupé a le meilleur F1 et le meilleur rappel, mais conserve 590 faux positifs. Tesseract page a un rappel plus bas et un F1 inférieur ; il produit moins de boîtes (315 contre 662) et moins de faux positifs (278 contre 590). Son CER/WER apparié porte sur seulement 37 régions (contre 72 pour MSER groupé) : il décrit les quelques mots bien localisés, pas la couverture globale. Le CER/WER + FP rend plus visible le coût des textes ajoutés par des boîtes parasites.

Les rapports détaillés avec chaque image sont dans [`outputs/ocr_improvement/final_holdout100`](../outputs/ocr_improvement/final_holdout100/).

## Protocole et limites des métriques

- Les quadrilatères ICDAR sont convertis en rectangles axis-aligned ; appariement greedy un-à-un au seuil IoU 0,5. Ce calcul ne reproduit pas l’évaluateur officiel.
- Les zones `###` sont gardées comme rectangles d’ignore. Après les appariements corrects, une prédiction non appariée est ignorée si au moins 50 % de sa surface recouvre une zone `###`. C’est une règle locale approximative.
- `CER/WER` pénalise les annotations manquées comme suppressions et calcule les erreurs OCR sur les zones appariées ; le texte des faux positifs est exclu de ces deux colonnes.
- `CER/WER + FP` ajoute le texte de chaque fausse boîte comme insertion. Ces taux locaux peuvent dépasser 100 % ; ce ne sont pas des mesures ICDAR officielles.
- CER/WER appariés excluent entièrement les mots manqués et ne doivent donc jamais être présentés seuls.
- La confiance Tesseract n’est ni calibrée ni garantie d’être correcte ; dans `tesseract_page`, elle sert aussi au filtrage des propositions.
- La détection MSER et les règles de regroupement restent sensibles aux petits caractères, à la perspective, au flou, à l’orientation et aux textures. La méthode page entière peut manquer des zones à faible confiance.

## Dépendances et vérifications

L’application reste CPU et ne nécessite pas de nouvelle bibliothèque Python ni de poids de détecteur neuronal. `models/tessdata/` contient les données `eng` et `fra` ; le binaire Tesseract demeure requis. Le modèle français provient de [`tessdata_fast`](https://github.com/tesseract-ocr/tessdata_fast), variante entière rapide pour Tesseract LSTM 4/5 ; ses fichiers amont sont sous Apache-2.0. Le choix de PSM suit les indications officielles Tesseract : PSM 8 pour un mot, 6 pour un bloc, 11 pour du texte dispersé.

Vérifications réalisées : `configure_tesseract()` trouve la version 5.4.0 dans son emplacement Windows même si `tesseract.exe` n’est pas dans le `PATH`; Python voit `eng` et `fra`; la webapp traite l’image Oracle, renvoie 7 zones et sert les trois téléchargements JPG/TXT/JSON; le contrôle sans texte renvoie 0 zone; les 24 tests unitaires couvrent chargement, erreur, OCR, sélection automatique de langue/PSM, filtrage des fragments parasites et téléchargements.

## Mode automatique de l’interface

Pour éviter de demander à l’utilisatrice de choisir une langue ou un PSM à chaque image, la plateforme sélectionne maintenant **Automatique** par défaut. Elle exécute Tesseract sur la page entière sans seuillage adaptatif, agrandit 2× les images dont le plus grand côté ne dépasse pas 1 600 pixels, compare les modèles `eng` et `fra` chacun en PSM 6 et PSM 11, puis choisit la sortie qui obtient le score heuristique le plus élevé. Ce score favorise le nombre de caractères/mots conservés et leurs confiances Tesseract. Les réglages manuels sont regroupés dans « Options avancées ».

Cette sélection est une aide de démarrage, pas une nouvelle métrique de fiabilité. Les confiances Tesseract peuvent être élevées sur un texte incomplet ou erroné. Le mode automatique conserve le seuil de filtrage de 60/100, rejette les symboles seuls et demande au moins un mot contenant trois lettres ; cela réduit les fragments de décor, mais peut omettre un texte réel constitué uniquement de mots très courts. La comparaison de deux langues et deux PSM demande quatre passages OCR et peut augmenter le temps de calcul. Le mode automatique a été vérifié sur l’image synthétique `HELLO TEXT`, le contrôle français accentué et des tests ciblés de fragments parasites et de faible confiance. Il n’a pas été mesuré sur le holdout ICDAR ni sur les images des captures, car l’application supprime l’upload temporaire après chaque analyse.

Pour relancer les tests unitaires :

```powershell
cd C:\Users\Pc\Desktop\Computer_Vision
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
