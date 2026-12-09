# TextVision — détection et reconnaissance de texte

Projet pédagogique de Computer Vision pour localiser du texte dans une image et le lire avec Tesseract. Le traitement se fait sur CPU. Le projet ne réentraîne pas Tesseract et ne prétend pas atteindre une reconnaissance parfaite.

## Installation Windows

Depuis PowerShell, à la racine du projet :

```powershell
cd C:\Users\Pc\Desktop\Computer_Vision
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Tesseract OCR doit être installé sur Windows. Le projet repère aussi l’installation habituelle `C:\Program Files\Tesseract-OCR\tesseract.exe`, même si elle n’est pas dans le `PATH`. Les fichiers de langue anglais et français sont fournis sous `models\tessdata\`; le programme Tesseract lui-même reste nécessaire. Vérifie la configuration avec :

```powershell
.\.venv\Scripts\python.exe -c "from textocr.recognizer import configure_tesseract, available_languages; configure_tesseract(); print(available_languages())"
```

Résultat attendu dans l’environnement livré : `['eng', 'fra']`.

## Lancer la plateforme web

```powershell
cd C:\Users\Pc\Desktop\Computer_Vision
.\lancer_plateforme.bat
```

Ouvre l’adresse imprimée dans le terminal. Le serveur prend le premier port libre à partir de 5000. Dans la page, la méthode **Détecteur appris v3** est présélectionnée : charge ton image avec le bouton **Choisir une image**, puis clique sur **Analyser l’image**. Il n’y a rien à copier dans un dossier de données ni à régler. Après une modification du code, relance le serveur et charge l’image à nouveau, car les envois sont supprimés après chaque analyse.

Le détecteur appris v3 utilise un modèle préentraîné de détection de texte (DB PP-OCRv3, OpenCV Zoo, 2,4 Mo, `models/text_detection/`), exécuté sur CPU par OpenCV. Il repère les lignes de texte, les redresse, puis les fait lire par Tesseract en anglais ou en français. Compter 1 à 4 s par image. Détails, mesures et limites : [docs/amelioration_v3.md](docs/amelioration_v3.md).

L’**hybride v2** (vote entre six lectures Tesseract et boîtes MSER vérifiées, [docs/amelioration_v2.md](docs/amelioration_v2.md)) reste disponible dans les options avancées.

L’ancien mode automatique reste disponible dans les options avancées, sous le nom **Automatique v1**. Il agrandit 2× les images dont le plus grand côté ne dépasse pas 1 600 pixels, compare eng/fra et PSM 6/11, puis choisit **une** sortie à l’aide d’une heuristique (confiance ≥ 60, au moins un mot de trois lettres).

Les **Options avancées (facultatives)** permettent de choisir séparément la méthode, la langue, le prétraitement et un PSM fixe. Toutes les méthodes historiques restent disponibles. Le détecteur appris v3 a le meilleur F1 local sur tous les lots mesurés (voir plus bas).

La page affiche l’original, les boîtes, les mots, les coordonnées et les confiances Tesseract. Tu peux télécharger l’image annotée, le `.txt` ou le `.json`.

L’application fonctionne localement ; une image personnelle sans annotations donne des prédictions, pas un score de précision. La confiance Tesseract n’est pas une probabilité de justesse. Pour arrêter le serveur, reviens au terminal et fais `Ctrl+C`.

## Méthodes disponibles

- `learned` (défaut de la plateforme, v3) : détecteur de texte appris DB (OpenCV DNN, CPU) et lecture Tesseract de chaque ligne redressée.
- `hybrid` (v2) : vote entre six lectures Tesseract de la page, complété par les boîtes MSER groupé vérifiées par OCR.
- `auto` (Automatique v1) : Tesseract sur page entière, comparaison anglais/français et PSM 6/11, puis sélection heuristique d’une seule sortie.
- `mser_baseline` : version historique gardée comme référence.
- `mser_grouped` : MSER avec filtrage et regroupement de composants en lignes ; meilleur F1 avant la v2.
- `connected_components` : seuillage d’Otsu et composantes connexes, entièrement OpenCV/CPU.
- `tesseract_page` : Tesseract fournit directement boîtes de mots et texte depuis toute l’image. PSM 11 convient au texte dispersé ; PSM 6 traite un bloc uniforme. Cette méthode réduit les boîtes parasites mais manque plus de zones sur ICDAR.

Pour les détecteurs OpenCV, l’image d’origine sert à localiser le texte ; le prétraitement optionnel s’applique au recadrage OCR. PSM 8 suppose un mot, PSM 7 une ligne, PSM 6 un bloc et PSM 11 du texte dispersé. La page web propose anglais, français et anglais + français. Sur l’image de contrôle, `fra` seul restitue mieux les accents que `eng+fra`.

## Démonstration en ligne de commande

Créer l’image synthétique de démonstration, puis traiter une image :

```powershell
.\.venv\Scripts\python.exe -m textocr.demo --out data\demo
.\.venv\Scripts\python.exe -m textocr.cli --image data\demo\demo_sign.png --out outputs\demo --preprocess none --detector mser_grouped --lang eng --psm 8
```

Les résultats se trouvent sous `outputs\demo\`. Pour ta propre image :

```powershell
.\.venv\Scripts\python.exe -m textocr.cli --image "data\images\ma_photo.jpg" --out "outputs\ma_photo" --preprocess none --detector mser_grouped --lang fra --psm 8
```

## ICDAR et reproduction de l’évaluation

Les 1 000 images et annotations ICDAR 2015 Task 4.1 sont dans `data\icdar\images\` et `data\icdar\annotations\`. Le jeu provient de la partie entraînement du challenge. Les listes du nouveau réglage/holdout sont dans `data\icdar\split_ocr_quality_v1.json`.

Pour reproduire la mesure finale de MSER groupé sur les 100 images du holdout local :

```powershell
.\.venv\Scripts\python.exe -m textocr.batch --images data\icdar\images --id-list data\icdar\quality_holdout100.txt --out outputs\reproduction\mser_grouped --preprocess none --detector mser_grouped --lang eng --psm 8 --ocr-mode legacy
.\.venv\Scripts\python.exe -m textocr.evaluate --images data\icdar\images --ground-truth data\icdar\annotations --id-list data\icdar\quality_holdout100.txt --results outputs\reproduction\mser_grouped --out outputs\reproduction\mser_grouped\evaluation.json --iou 0.5
```

Évalue chaque méthode dans un dossier de résultats séparé pour ne pas les mélanger. Les sorties de la présente comparaison sont déjà enregistrées sous `outputs\ocr_improvement\final_holdout100\`.

Le rapport local utilise un IoU de 0,5 et des rectangles englobants ; il ne reproduit pas le protocole polygonal officiel ICDAR. Il rapporte la détection (P/R/F1), le CER/WER avec les mots manqués comptés comme suppressions, les scores appariés, ainsi que `cer_with_fp`/`wer_with_fp` où le texte des fausses boîtes est compté comme insertion. Aucun de ces résultats n’est un score officiel ICDAR.

## Résultat synthétique du nouveau holdout

Sur les 100 images finales (488 zones annotées), MSER groupé obtient F1 **12,52 %** (72 TP, 590 FP, 416 FN). Tesseract page PSM 11 obtient F1 **9,22 %** (37 TP, 278 FP, 451 FN) : il rend moins de boîtes et de faux positifs, au prix d’un rappel plus bas. Le diagnostic détaillé, les exemples et les limites sont dans [le rapport d’amélioration OCR](docs/amelioration_ocr.md). Ces résultats restent faibles et locaux ; ils ne démontrent pas une reconnaissance générale fiable.

## Amélioration v3 : détecteur appris

| F1 local | Validation (60) | Test v2 (100) | Test v3 (100) | Ancien holdout (100) |
|---|---:|---:|---:|---:|
| MSER groupé | — | 12,00 % | 9,81 % | 12,52 % |
| Hybride v2 | 23,16 % | 17,68 % | 13,61 % | 22,83 % |
| **Détecteur appris v3** | **66,22 %** | **62,96 %** | **52,41 %** | **60,61 %** |

Réglages choisis sur la validation seule ; le test v3 porte sur 100 images jamais utilisées auparavant. Ces mesures sont locales et ne sont pas des scores officiels ICDAR. Environ la moitié des mots annotés restent manqués, et le modèle préentraîné a peut-être vu des images proches d’ICDAR. Reproduire : `evaluer_v2.bat test3`. Tableau complet : [docs/amelioration_v3.md](docs/amelioration_v3.md).

## Amélioration v2 : validation et test séparés

Nouveau découpage tiré de 415 images ICDAR jamais utilisées : 60 images de validation (choix et réglage de la méthode) et 100 images de test (exécution unique, réglages figés). Voir `data/icdar/split_v2_validation_test.json`.

| Test v2, 100 images, 470 zones | TP / FP / FN | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|
| MSER baseline | 38 / 723 / 432 | 4,99 % | 8,09 % | 6,17 % |
| MSER groupé | 65 / 548 / 405 | 10,60 % | 13,83 % | 12,00 % |
| Composantes connexes | 35 / 583 / 435 | 5,66 % | 7,45 % | 6,43 % |
| Tesseract page PSM 11 | 25 / 241 / 445 | 9,40 % | 5,32 % | 6,79 % |
| Automatique v1 | 42 / 225 / 428 | 15,73 % | 8,94 % | 11,40 % |
| **Hybride v2** | 54 / 87 / 416 | **38,30 %** | 11,49 % | **17,68 %** |

Ces mesures sont locales et ne constituent pas des scores officiels ICDAR. Le rappel reste faible : l’hybride manque environ 89 % des mots annotés. Pour reproduire : `evaluer_v2.bat test`. Détails, intervalles de confiance et résultats sur l’ancien holdout : [docs/amelioration_v2.md](docs/amelioration_v2.md).

## Tests et fichiers utiles

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Les tests couvrent les détecteurs, les métriques, l’image synthétique, l’image sans texte, le modèle français, le mode page entière et les téléchargements de l’application web. Les documents utiles pour la soutenance sont [les notes de soutenance](docs/soutenance.md), [le rapport](docs/rapport.md), [la comparaison détaillée](docs/comparaison_methodes.md) et [le plan de diaporama](docs/diaporama_soutenance.md).

## Limites à annoncer

MSER et les composantes connexes s’appuient sur la forme et le contraste, pas sur une compréhension du texte. Ils peuvent manquer les textes petits, inclinés ou à faible contraste et produire des fausses boîtes sur les logos et textures. Tesseract dépend du recadrage, de la résolution, de la langue et du mode PSM. Le mode page entière diminue les faux positifs ici mais détecte moins de mots ; aucune méthode testée n’est suffisamment fiable pour prétendre à une transcription exhaustive des scènes ICDAR.
