# Amélioration v3 — détecteur de texte appris (DB) + Tesseract

Date : 9 décembre 2026. Mesures **locales** sur des images du jeu d’**entraînement** ICDAR 2015 Task 4.1, rectangles englobants, appariement IoU ≥ 0,5. **Ce ne sont pas des scores officiels ICDAR.** Les résultats antérieurs (baseline, MSER groupé, composantes connexes, Tesseract page, auto v1, hybride v2) sont conservés et restent reproductibles (`docs/amelioration_ocr.md`, `docs/amelioration_v2.md`).

## 1. Point de départ : trois échecs sur des images réelles

Images chargées dans l’interface par l’utilisatrice (non conservées par l’application ; reproduites à partir des captures d’écran, donc en qualité réduite) :

| Image | v2 (hybride ou MSER) | Cause diagnostiquée |
|---|---|---|
| Couverture « Holy Bible » (texte clair sur fond noir) | `Hol`, `DID` | MSER coupe les mots (le « y » descend sous la ligne, « Bible » se réduit à « ibl »). Tesseract lit ces fragments avec 60 à 94 % de confiance. La page entière ne lit rien, même agrandie 3 ou 4 fois ou en couleurs inversées. Sur une copie un peu plus petite, la même méthode lisait `Holy Bible` : le résultat dépend de la résolution. |
| Écran « Translate » (texte blanc ≈ 12 px sur fond flou) | `ans,` | Texte lu seulement à 4× et pour certaines tailles d’origine ; MSER ne trouve que « rans » et « ate ». |
| Affiche « MUSIC Vibes » | `VECTOR` (MSER groupé + adaptatif choisi dans les options) | Lettres 3D et script décoratif : hors de portée de Tesseract. |

Les retouches testées (agrandissement plus fort, inversion des couleurs, marges autour des boîtes) ne corrigeaient ces cas que pour certaines tailles d’image. Le point faible était la **détection** : MSER repère des formes, pas des mots.

## 2. Méthode `learned` (fichier `textocr/learned.py`)

1. **Détection** : modèle préentraîné **DB PP-OCRv3 anglais** d’OpenCV Zoo (ONNX, 2,4 Mo, Apache-2.0 ; voir `models/text_detection/README.md`), exécuté sur CPU par `cv2.dnn.TextDetectionModel_DB`. Aucune bibliothèque Python ajoutée. L’image est donnée au réseau avec un grand côté égal à 1,25 × sa taille, borné entre 1 280 et 1 920 px (multiple de 32, proportions conservées).
2. **Lecture** : chaque zone (quadrilatère, éventuellement incliné) est redressée par une transformation perspective et agrandie à ≈ 48 px de haut. Tesseract la lit comme une ligne (PSM 7) en anglais et en français ; la langue dont la confiance moyenne est la plus élevée est gardée.
3. **Boîtes par mot** : les boîtes de mots de Tesseract sont reprojetées dans l’image d’origine.
4. **Filtre** : on retire les mots sans lettre ni chiffre. Une ligne est gardée seulement si elle contient au moins un mot de 3 caractères alphanumériques ou plus ; dans ce cas, ses mots courts sont gardés (« live in the moment »). Pas de seuil sur la confiance Tesseract : c’est le meilleur réglage en validation.

Le projet **n’entraîne pas** ce modèle ; il l’utilise tel quel pour localiser le texte. Durée : ≈ 1 à 4 s par image sur le PC du projet.

## 3. Protocole

- **Validation** : les 60 images `v2_validation60.txt`, seules utilisées pour choisir les réglages. Variantes essayées : taille d’entrée 736, 1 024, 1 280, 1 600 ou 1 920 px ; langue anglaise seule ou meilleure langue ; seuil de confiance 0 à 75 ; règles pour les mots courts (≥ 3 caractères, ancre de 3 caractères, ancre de 2 caractères) ; union avec l’hybride v2. L’union dégradait le F1 et a été écartée.
- **Test v2** (`v2_test100.txt`) : n’avait servi qu’à mesurer la v2, jamais à régler la v3.
- **Test v3** (`v3_test100.txt`, `split_v3_test.json`, graine 20261211) : 100 nouvelles images tirées des 255 identifiants encore jamais utilisés.
- **Ancien holdout** `quality_holdout100.txt` : continuité avec les résultats historiques.
- Une seule correction après le début des tests : `img_24` (test v3) faisait planter le redressement, car le détecteur avait rendu une zone dégénérée (« Singular matrix »). Ces zones sont désormais ignorées. Cela ne change rien aux autres lots, qui n’avaient aucune zone de ce type (sinon le calcul aurait planté), et le test v3 a été relancé en entier.

## 4. Résultats

### F1 par lot

| Méthode | Validation (60) | Test v2 (100) | Test v3 (100) | Ancien holdout (100) |
|---|---:|---:|---:|---:|
| MSER baseline | — | 6,17 % | 3,72 % | 4,75 % |
| MSER groupé | — | 12,00 % | 9,81 % | 12,52 % |
| Composantes connexes | — | 6,43 % | 3,94 % | 10,02 % |
| Tesseract page PSM 11 | — | 6,79 % | 4,74 % | 9,22 % |
| Automatique v1 | 15,64 % | 11,40 % | 8,56 % | 13,62 % |
| Hybride v2 | 23,16 % | 17,68 % | 13,61 % | 22,83 % |
| **Détecteur appris v3** | **66,22 %** | **62,96 %** | **52,41 %** | **60,61 %** |

### Détail du détecteur appris

| Lot | Zones | Boîtes | TP / FP / FN | Précision | Rappel | F1 | CER / WER | CER / WER + FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 251 | 196 | 148 / 48 / 103 | 75,51 % | 58,96 % | 66,22 % | 48,21 / 62,20 % | 61,64 / 81,10 % |
| Test v2 | 470 | 340 | 255 / 85 / 215 | 75,00 % | 54,26 % | 62,96 % | 52,70 / 67,37 % | 63,94 / 85,26 % |
| Test v3 | 414 | 292 | 185 / 107 / 229 | 63,36 % | 44,69 % | 52,41 % | 61,99 / 72,05 % | 78,91 / 97,83 % |
| Ancien holdout | 488 | 304 | 240 / 64 / 248 | 78,95 % | 49,18 % | 60,61 % | 56,06 / 66,53 % | 65,41 / 79,59 % |

Bootstrap apparié par image (2 000 tirages), IC à 95 % du gain de F1 contre l’hybride v2 : +35,6 à +53,1 points (test v2) ; +29,3 à +46,1 points (ancien holdout).

L’écart entre les deux tests (63 % contre 52 %) montre la variabilité d’un lot de 100 images à l’autre : il faut retenir une fourchette, pas un chiffre unique.

### Images réelles (copies tirées des captures, pas les fichiers d’origine)

| Image | Résultat v3 |
|---|---|
| Holy Bible (deux tailles testées) | `Holy`, `Bible` |
| Translate (deux tailles testées) | `OTranslate` / `QTranslate` : le mot est trouvé, mais l’icône ronde est lue comme une lettre |
| Music Vibes | `VECTOR TEXT EFFECT`, `FULLY`, `with`… avec des erreurs (`400`, `EDITag,`, `Reptece`) ; « MUSIC Vibes » n’est pas lu |
| `street_signs.jpg` | `MARKET`, `SQUARE` (« THE VALLEY » manqué) |
| Badge Oracle | 10 mots, dont `Certified`, `Studio`, `Rel1` ; `Oracle` lu `Orade`, `AI` lu `Al` |

## 5. Limites

- Même avec ce détecteur, **environ 45 à 55 % des mots annotés restent manqués**, et le CER reste de 48 à 62 % (mots manqués comptés comme suppressions). Le système n’est pas fiable pour une transcription complète.
- Le détecteur DB est préentraîné ; ses données d’entraînement (PaddleOCR) peuvent recouvrir ICDAR 2015. Ces mesures peuvent donc être **optimistes** pour des photos totalement nouvelles.
- Le modèle de détection est anglais. La lecture reste limitée aux modèles Tesseract installés (`eng`, `fra`) ; l’espagnol n’est pas installé.
- Les textes manuscrits, calligraphiés, 3D ou très décoratifs restent mal lus : la détection peut les trouver, mais Tesseract ne sait pas les lire.
- Les icônes collées au texte peuvent être lues comme des lettres (`OTranslate`).
- La confiance Tesseract n’est pas une probabilité de justesse.

## 6. Reproduire

```powershell
cd C:\Users\Pc\Desktop\Computer_Vision
.\evaluer_v2.bat validation
.\evaluer_v2.bat test
.\evaluer_v2.bat test3
.\evaluer_v2.bat holdout
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Commande unitaire :

```powershell
.\.venv\Scripts\python.exe -m textocr.batch --images data\icdar\images --id-list data\icdar\v3_test100.txt --out outputs\v3_test100\learned --detector learned --preprocess none --lang auto --psm auto --workers 4
.\.venv\Scripts\python.exe -m textocr.evaluate --images data\icdar\images --ground-truth data\icdar\annotations --id-list data\icdar\v3_test100.txt --results outputs\v3_test100\learned --out outputs\v3_test100\learned_evaluation_local.json --iou 0.5
```
