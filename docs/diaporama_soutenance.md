# Plan de diaporama — TextVision

## 1. Sujet et question

**Détection et reconnaissance de texte dans les images.** Comment le détecteur, le regroupement des caractères et le mode de segmentation OCR influencent-ils la transcription sur CPU ?

## 2. Pourquoi le texte de scène est difficile

Taille, perspective, rotation, flou, contraste, éclairage et arrière-plan varient. Les textures et logos ressemblent parfois à des lettres. Distinguer les erreurs de localisation et de lecture.

## 3. Architecture

Image → MSER / composantes connexes / Tesseract page entière → boîtes → Tesseract → annotation et JSON. Préciser que Tesseract est pré-entraîné et non réentraîné pour ce projet ; exécution CPU, langues `eng`/`fra`.

## 4. Baseline et diagnostic

Montrer le badge Oracle `OFAASOFA.jpeg`. Composantes connexes + adaptatif produisaient `Foundat` et `ate`. Les boîtes coupent les mots ; les confidences 90/96 n’indiquent pas que le mot est complet. Le mode page PSM 11 récupère 7 mots mais manque encore des éléments.

## 5. Modifications et choix

Les détecteurs OpenCV utilisent maintenant l’image originale. L’adaptatif s’applique seulement à l’OCR. Les tests montrent qu’il n’améliore pas la transcription agrégée sur le lot de réglage, donc il est désactivé par défaut. Le redimensionnement 2× des crops n’a pas réduit CER/WER ; il n’est pas sélectionné. MSER groupé et sa baseline sont conservés. Tesseract page reste un choix supplémentaire pour les mots fragmentés.

## 6. Données et séparation

1 000 images et annotations ICDAR 2015 Task 4.1 fournies dans le projet. 40 identifiants pour régler les filtres ; 100 autres pour la comparaison finale. Les identifiants ont été exclus des anciens splits et rapports. Les listes versionnées figurent dans `data/icdar/split_ocr_quality_v1.json`. Ce sont des images du train fourni, pas le test officiel.

## 7. Résultats de détection

100 images finales, 488 régions annotées, IoU locale 0,5 :

| Méthode | Précision | Rappel | F1 | TP / FP / FN |
|---|---:|---:|---:|---:|
| MSER baseline | 3,95 % | 5,94 % | 4,75 % | 29 / 705 / 459 |
| MSER groupé | 10,88 % | **14,75 %** | **12,52 %** | 72 / 590 / 416 |
| Composantes connexes | 8,77 % | 11,68 % | 10,02 % | 57 / 593 / 431 |
| Tesseract page PSM 11 | **11,75 %** | 7,58 % | 9,22 % | 37 / 278 / 451 |

Expliquer le compromis : MSER groupé couvre plus de zones et a le meilleur F1 ; le mode page produit moins de faux positifs, mais manque plus de zones.

## 8. Reconnaissance et CER/WER

Le CER/WER local inclut les mots non détectés comme suppressions, mais le texte des fausses boîtes est exclu. Les métriques appariées ne couvrent que les zones bien localisées. Les variantes `cer_with_fp`/`wer_with_fp` comptent le texte des fausses boîtes comme insertions. Sur le holdout : MSER groupé donne 90,18/95,10 % en CER/WER et 144,49/223,67 % avec insertions FP ; Tesseract page donne 93,80/93,88 % et 111,25/150,61 %. Ses valeurs appariées 4,88/18,92 % ne couvrent que 37 régions, contre 72 pour MSER groupé.

## 9. Limites et intégrité

Résultats locaux, pas officiels ICDAR ; quadrilatères réduits à des rectangles ; ignore `###` traité par une règle locale. Les valeurs faibles indiquent que les méthodes heuristiques ne conviennent pas encore à une lecture exhaustive des scènes. Ne jamais présenter une confiance Tesseract comme une probabilité de justesse.

## 10. Conclusion et suite

Le pipeline, l’application et les téléchargements sont fonctionnels et les résultats sont reproductibles. MSER groupé est le meilleur compromis mesuré en F1 ; Tesseract page offre moins de boîtes et une autre couverture. Les prochaines étapes scientifiques sont un jeu de test officiel distinct, des annotations polygonales évaluées avec le protocole du benchmark et une comparaison avec un détecteur de texte compact dont le modèle serait versionné.

## Démo courte

Depuis PowerShell :

```powershell
cd C:\Users\Pc\Desktop\Computer_Vision
.\lancer_plateforme.bat
```

Ouvrir `http://127.0.0.1:5000`, charger `data/demo/demo_sign.png`, sélectionner MSER groupé, anglais et sans prétraitement. Montrer les boîtes `HELLO` et `TEXT`, les coordonnées et les téléchargements. Puis, pour les exemples avancés, charger `OFAASOFA.jpeg` avec Tesseract page PSM 11 ou `french_accents.png` avec la langue française.

Les résultats détaillés et le protocole sont dans [le rapport d’amélioration OCR](amelioration_ocr.md) et [le guide de soutenance](soutenance.md).
