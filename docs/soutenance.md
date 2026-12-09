# Guide de soutenance — TextVision

## 1. Sujet et objectif

Le projet détecte des zones de texte dans des images, puis transcrit leur contenu. La question à présenter est : **comment le choix du détecteur et le découpage de l’image influencent-ils la lecture OCR sur CPU ?**

Le projet n’entraîne pas un modèle OCR. Il compare des heuristiques OpenCV et s’appuie sur Tesseract déjà entraîné. Il faut présenter les résultats comme une étude de pipeline et d’erreurs, pas comme un nouveau modèle ni comme un score officiel ICDAR.

## 2. Pipeline à expliquer

1. L’image est chargée en couleur.
2. Un détecteur propose des boîtes de texte.
3. Pour les détecteurs OpenCV, chaque boîte est recadrée ; le prétraitement adaptatif est optionnel et s’applique au recadrage OCR. Les détecteurs OpenCV reçoivent toujours l’image d’origine : le seuillage d’Otsu n’est donc pas appliqué deux fois.
4. Le mode automatique compare les modèles `eng` et `fra` avec PSM 6 et PSM 11, puis choisit une proposition avec une heuristique de volume de texte et de confiance.
5. L’application dessine les boîtes et permet de télécharger l’image annotée, le texte et le JSON.

Les confiances sont des valeurs données par Tesseract sur les segments reconnus. Elles ne sont pas calibrées et ne prouvent pas que les mots sont complets.

## 3. Méthodes comparées

- **MSER baseline** : la version historique est gardée comme référence ; les candidats MSER sont regroupés avec une heuristique simple.
- **MSER groupé** : MSER est filtré et regroupé autour de lignes à hauteur et alignement proches. C’est le meilleur détecteur en F1 sur le nouveau holdout local.
- **Composantes connexes** : Otsu sur les deux polarités, filtrage géométrique, regroupement. Aucun poids neuronal ni GPU.
- **Mode automatique de la plateforme** : compare deux modèles de langue et PSM 6 (bloc uniforme) / PSM 11 (texte dispersé) sur toute l’image. Le choix est heuristique et la confiance n’est pas une preuve de correction.
- **Tesseract page entière fixe** : Tesseract produit ses propres boîtes et le texte sur toute la page. PSM 11 génère moins de boîtes que les méthodes OpenCV, mais manque davantage de régions sur le holdout.

Les modes PSM utiles à l’oral : 8 = un mot, 7 = une ligne, 6 = un bloc uniforme, 11 = texte dispersé. Dans l’interface, l’utilisateur peut laisser le mode automatique comparer `eng`/`fra` et PSM 6/11 ; les réglages manuels sont dans « Options avancées ».

## 4. Exemples à montrer

| Image | Avant | Réglage testé après | Interprétation |
|---|---|---|---|
| Démo `HELLO TEXT` | Avec MSER groupé + adaptatif, une boîte `HELLO T` : le reste du mot est coupé par la localisation. | Sans prétraitement, deux boîtes : `HELLO`, `TEXT`. Le mode page entière lit également les deux mots. | Le seuillage adaptatif n’est pas automatiquement bénéfique. |
| Texte sur plusieurs lignes synthétiques | MSER groupé reconnaît les quatre mots mais crée une boîte par mot. | Tesseract page PSM 6 lit `TEXT`, `DETECTION`, `SECOND`, `LINE`. | La segmentation en mots n’est pas la même chose qu’une boîte par ligne. |
| Texte français accentué | Tesseract anglais lit `Ecole francaise déjà vue` sans les accents attendus sur les deux premiers mots. | Modèle `fra`, PSM 6 : `École française déjà vue`. | Les fichiers de langue installés influencent l’orthographe reconnue. |
| Badge Oracle `OFAASOFA.jpeg` | Composantes connexes + adaptatif : `Foundat`, `ate` ; MSER groupé sans prétraitement : quelques fragments. | Page PSM 11 : `ORACLE`, `Foundations`, `Associate`, `Oracle`, `Fusion`, `Al`, `Agent`. | Amélioration visible, mais `Certified`, `Studio`, `Rel 1` sont encore manqués et `AI` devient `Al`. |
| Contrôle géométrique sans texte | 0 boîte sur les contrôles exécutés. | 0 boîte également avec Tesseract page. | Vérification fonctionnelle uniquement, pas une mesure générale du taux de faux positifs. |

L’image annotée du badge est dans `outputs/ocr_improvement/verified_examples/oracle/`. L’autre image personnelle mentionnée, `comment-ajouter-du-texte-sur-une-photo.jpg`, n’est pas dans les fichiers trouvés ; elle doit être copiée sous `data/analysis_samples/` ou jointe pour une analyse.

## 5. Réglage et test indépendant

Les identifiants ICDAR déjà présents dans les splits et anciens rapports ont été écartés. `data/icdar/split_ocr_quality_v1.json` consigne la sélection : 40 images de réglage et 100 images finales disjointes. Les méthodes finales et paramètres ont été choisis à partir du lot de réglage, puis gelés avant d’ouvrir le lot final.

Sur les 40 images de réglage, le F1 de détection est 5,38 % pour MSER baseline, 10,93 % pour MSER groupé, 7,83 % pour composantes connexes et 10,27 % pour Tesseract page PSM 11. Le mode page a davantage de précision, mais un rappel inférieur à MSER groupé.

## 6. Comparaison finale mesurée

Le holdout contient 100 images et 488 zones annotées. Le seuil IoU est 0,5. Résultats locaux sur le jeu d’entraînement ICDAR fourni au projet :

| Méthode | Précision | Rappel | F1 | CER / WER* | TP / FP / FN |
|---|---:|---:|---:|---:|---:|
| MSER baseline | 3,95 % | 5,94 % | 4,75 % | 96,66 / 98,78 % | 29 / 705 / 459 |
| MSER groupé | 10,88 % | **14,75 %** | **12,52 %** | 90,18 / 95,10 % | 72 / 590 / 416 |
| Composantes connexes | 8,77 % | 11,68 % | 10,02 % | 92,96 / 96,33 % | 57 / 593 / 431 |
| Tesseract page PSM 11 | **11,75 %** | 7,58 % | 9,22 % | 93,80 / 93,88 % | 37 / 278 / 451 |

\* Le CER/WER classique inclut les mots manqués comme suppressions et l’OCR des boîtes appariées. Il n’ajoute pas le texte des faux positifs. Le rapport présente aussi des CER/WER avec ces textes comptés comme insertions : 144,49/223,67 % pour MSER groupé et 111,25/150,61 % pour Tesseract page.

**Interprétation à donner :** MSER groupé a le meilleur rappel et F1, mais encore 590 faux positifs et 416 omissions. Tesseract page crée moins de boîtes et moins de faux positifs, mais son rappel baisse. Le CER/WER apparié de Tesseract page (4,88/18,92 %) ne porte que sur 37 zones correctement appariées ; celui de MSER groupé porte sur 72. Il ne faut pas présenter le score apparié isolément.

Les résultats locaux ne sont pas les scores officiels ICDAR : les polygones ont été ramenés à des rectangles et l’évaluateur local a ses propres règles d’ignore.

## 7. Protocole de métriques

- Les boîtes sont appariées une seule fois, par IoU décroissant, si IoU ≥ 0,5.
- Les régions annotées `###` sont ignorées. Après appariement des régions valides, une boîte non appariée est ignorée si au moins la moitié de sa surface recouvre un rectangle `###`.
- Un mot non détecté reçoit une hypothèse vide ; il compte comme suppression pour le CER/WER end-to-end.
- Le CER/WER classique n’ajoute pas le texte des fausses détections. Les métriques supplémentaires `cer_with_fp` et `wer_with_fp` l’ajoutent comme insertion ; elles peuvent dépasser 100 %.
- Le CER/WER apparié mesure l’OCR uniquement quand la boîte a été correctement localisée.
- Les quadrilatères ICDAR sont approximés par des rectangles axis-aligned ; ces règles locales ne reproduisent pas l’évaluation officielle.

## 8. Démonstration de la plateforme

Dans PowerShell, ouvrir un seul terminal à la racine et exécuter :

```powershell
cd C:\Users\Pc\Desktop\Computer_Vision
.\lancer_plateforme.bat
```

Ouvrir l’adresse imprimée par le lanceur, charger `data/demo/demo_sign.png`, garder le mode automatique puis cliquer **Analyser l’image**. Montrer l’original, l’annotation, le texte reconnu et le PSM choisi, puis télécharger le JSON et le JPG.

Pour illustrer le français, charger `data/ocr_quality_samples/french_accents.png` en mode automatique ; le contrôle a sélectionné le modèle français et restitué les accents. Pour montrer le compromis sur le badge, charger `OFAASOFA.jpeg` et comparer le mode automatique avec MSER groupé.

Pour vérifier le logiciel avant la soutenance :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 9. Questions possibles du jury

**Pourquoi MSER ?** Méthode classique, interprétable et CPU qui fournit une baseline sans entraînement.

**MSER comprend-il le texte ?** Non. Il repère des régions de contraste ; le regroupement et Tesseract interviennent ensuite.

**Pourquoi garder Tesseract page entière ?** Il évite que l’heuristique de regroupement découpe des mots. Sur le badge, il récupère davantage de mots ; sur ICDAR, il perd du rappel. C’est une option selon l’image, pas un remplacement universel.

**Pourquoi ne pas utiliser un grand modèle neuronal ?** Le projet cible l’exécution locale sur CPU et l’installation légère. Un détecteur neuronal comme EAST demanderait des poids et un protocole de dépendances supplémentaires ; aucune comparaison de ce type n’a été exécutée ici.

**Le projet est-il fiable ?** Il est reproductible et l’application fonctionne, mais les scores ICDAR locaux sont faibles. Il sert à démontrer le pipeline, les compromis et les erreurs, pas à garantir une transcription exhaustive.

## 10. Limites et suite scientifique

Les textes inclinés, minuscules, flous ou à faible contraste restent difficiles. Les textures, logos et contours créent des faux positifs. Le regroupement est principalement horizontal. Le modèle français a été vérifié sur un contrôle synthétique, pas sur un corpus français varié. Pour évaluer sérieusement la généralisation, il faut obtenir un jeu de test séparé du portail ICDAR, respecter son protocole officiel, vérifier des annotations polygonales, étudier les résultats par langue/orientation/taille et comparer éventuellement un détecteur de scène léger avec son modèle documenté.

Le diagnostic, le tableau complet, les commandes d’évaluation et les résultats détaillés sont dans [docs/amelioration_ocr.md](amelioration_ocr.md).
