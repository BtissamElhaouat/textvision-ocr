# Premier essai exploratoire sur ICDAR 2015 Task 4.1

Ce relevé correspond au tout premier échantillon exploratoire de 100 images, utilisé pour diagnostiquer l’ancienne baseline. Il est exclu des comparaisons finales, car il a servi à inspecter les erreurs. Les résultats réglage/holdout postérieurs sont dans [comparaison_methodes.md](comparaison_methodes.md).

## Données vérifiées

Les deux archives reçues contenaient 1 000 fichiers chacune : `img_1.jpg` à `img_1000.jpg` et leurs annotations `gt_img_1.txt` à `gt_img_1000.txt`. Les noms d’origine ont été conservés sous `data/icdar/images/` et `data/icdar/annotations/`. Vérifications après extraction : 1 000 annotations, 1 000 JPEG décodables par OpenCV, correspondance complète des identifiants. Les entrées `###` ont été exclues comme zones « don't care ».

## Protocole réellement exécuté

La totalité du lot n’a pas été traitée : un premier essai exhaustif a été interrompu après 38 images (75 fichiers de résultats : 38 sans prétraitement, 37 adaptatifs), car les deux variantes sont lentes sur CPU. Ces prédictions partielles sont conservées dans `outputs/icdar_incomplete/` à titre d’audit, mais ne sont pas évaluées.

À la place, `textocr.batch --max-images 100` sélectionne 100 fichiers répartis uniformément dans l’ordre naturel des identifiants, de `img_1.jpg` à `img_1000.jpg`. Les deux modes ont tous deux terminé : 200 exécutions, zéro erreur, 100 images par mode. Les prédictions et annotations produites sont dans `outputs/icdar_sample100/`.

Configuration : Python 3.14.7, OpenCV 5.1.0, pytesseract 0.3.13, Tesseract 5.4.0, langue `eng`, MSER `min_area=60`, `max_area=12000`, OCR `psm=7`, appariement par IoU ≥ 0,5. Chaque transcription manquée contribue avec une chaîne vide au CER/WER.

## Résultats sur l’échantillon

| Variante | GT | Boîtes proposées | TP | FP | FN | Précision micro | Rappel micro | F1 micro | CER micro | WER micro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sans prétraitement | 406 | 632 | 13 | 619 | 393 | 0,0206 | 0,0320 | 0,0250 | 0,9819 | 0,9976 |
| Adaptatif | 406 | 417 | 15 | 402 | 391 | 0,0360 | 0,0369 | 0,0365 | 0,9767 | 0,9952 |

Les métriques sont micro-agrégées sur les 100 images de chaque variante, et proviennent de `outputs/icdar_sample100/evaluation.json`. Dans cet échantillon, le seuillage adaptatif réduit les faux positifs de 619 à 402 et améliore légèrement précision, rappel et OCR. Le rappel reste inférieur à 4 % : cette implémentation MSER n’est pas adéquate pour reconnaître la plupart des régions de cette base.

## Interprétation et limites

L’inspection des images annotées montre des boîtes MSER qui fusionnent de grandes zones, des fragments de caractères et des éléments d’arrière-plan ; les petites inscriptions inclinées ou floues sont généralement manquées. Cette faiblesse du détecteur contamine le résultat de reconnaissance : avec une détection manquée, Tesseract ne reçoit jamais le texte correspondant. Le CER/WER end-to-end sont donc presque 1 et incluent explicitement les régions manquées.

Ces chiffres ne sont pas le score officiel ICDAR : les quadrilatères des annotations sont convertis en rectangles axis-aligned, l’appariement utilise un IoU rectangulaire ≥ 0,5, et l’échantillon couvre seulement 100 des 1 000 images. Les 1 000 images fournies sont le jeu d’entraînement ; utiliser tout ce jeu pour le réglage puis annoncer le même score comme généralisation créerait un biais. Pour une soutenance, présenter ces résultats comme une baseline faible, garder un sous-ensemble de validation séparé, puis comparer une détection de texte conçue pour scènes (par exemple EAST) avant de conclure.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m textocr.batch --images data\icdar\images --out outputs\icdar_sample100 --preprocess both --max-images 100
.\.venv\Scripts\python.exe -m textocr.evaluate --images data\icdar\images --ground-truth data\icdar\annotations --results outputs\icdar_sample100 --out outputs\icdar_sample100\evaluation.json --iou 0.5
```

Pour traiter toutes les images, retirer `--max-images 100` ; le calcul est sensiblement plus long. Le batch incomplet a été déplacé vers `outputs/icdar_incomplete/` afin qu’il ne soit pas confondu avec l’évaluation complète.
