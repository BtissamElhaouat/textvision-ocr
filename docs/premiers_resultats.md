# Premier essai sur image réelle

## Données et protocole

Image unique `data/real/street_signs.jpg`, récupérée depuis Wikimedia Commons ; crédit et statut de licence sont consignés dans `data/real/README.md`. Trois annotations rectangulaires ont été tracées manuellement dans `data/annotations/street_signs.json`. Elles sont approximatives : ce test vérifie le comportement et la chaîne d’évaluation, il ne constitue pas un benchmark.

Commande exécutée :

```powershell
python -m textocr.cli --image data/real/street_signs.jpg --out outputs/real --preprocess both --tesseract-cmd "C:\Program Files\Tesseract-OCR\tesseract.exe"
python -m textocr.evaluate --images data/real --ground-truth data/annotations --results outputs/real --out outputs/real/evaluation.json --iou 0.5
```

Configuration observée : Python 3.14.7, OpenCV 5.1.0, pytesseract 0.3.13, Tesseract 5.4.0, langue `eng`, MSER `min_area=60`, `max_area=12000`, OCR `psm=7`. La même configuration est utilisée dans les deux variantes ; seuls les pixels donnés à MSER diffèrent.

## Résultats exploratoires

| Prétraitement | Boîtes proposées | Vrais positifs | Faux positifs | Faux négatifs | Précision | Rappel | F1 | CER | WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Aucun | 15 | 3 | 12 | 0 | 0,20 | 1,00 | 0,33 | 0,36 | 0,75 |
| Adaptatif | 6 | 1 | 5 | 2 | 0,17 | 0,33 | 0,22 | 0,95 | 1,00 |

Les chiffres viennent directement de `outputs/real/evaluation.json`, à IoU ≥ 0,5. Le résultat sans prétraitement retrouve les trois régions annotées mais propose de nombreuses zones non textuelles. Le seuillage adaptatif réduit ici le nombre de propositions, mais fusionne des mots voisins et détériore la transcription. Cela illustre pourquoi le prétraitement doit être mesuré plutôt que présumé utile.

## Limites de l’essai

Une seule photo et trois annotations manuelles ne permettent aucune conclusion générale. Les annotations sont des rectangles approximatifs ; l’évaluateur convertit également les polygones ICDAR en rectangles axis-aligned. La méthode de regroupement de MSER produit des propositions de caractères / segments et les fusionne imparfaitement. Les sorties annotées sont dans `outputs/real/` pour inspection. Le jeu ICDAR a depuis été ajouté sous `data/icdar/`; son évaluation exploratoire sur 100 images est détaillée dans [resultats_icdar_echantillon.md](resultats_icdar_echantillon.md).
