# Validation de la démo synthétique

Le tableau ci-dessous est un instantané antérieur conservé dans `outputs/demo/`, produit sur le panneau synthétique `OPEN 24 HOURS` avec la baseline MSER et Tesseract `psm 7`. Il vérifie le comportement de cette ancienne configuration. Le script de démo a ensuite été ajusté pour donner un exemple stable avec MSER groupé.

Environnement : Python 3.14.7, OpenCV 5.1.0, pytesseract 0.3.13, Tesseract 5.4.0.20240606, données de langue `eng` installées. MSER : aire minimale 60, maximale 12000 ; Tesseract : `psm 7`.

| Variante | Zones détectées | Texte reconnu par boîte | Confiance renvoyée par Tesseract |
|---|---:|---|---|
| Sans prétraitement | 3 | `OPEN` · `24 HOU` · `RS` | 96,0 · 93,5 · 94,0 |
| Adaptatif | 3 | `OPEN` · `24` · `HOURS` | 96,0 · 94,0 · 96,0 |

Ici, le prétraitement modifie le regroupement des caractères et améliore la séparation de `HOURS`. Les confiances sont celles fournies par Tesseract pour les mots reconnus ; ce ne sont pas des probabilités calibrées. La scène étant simple et synthétique, ces observations ne préjugent pas des performances sur des photos naturelles.

Pour cet instantané, le pipeline a enregistré un JPEG annoté et un JSON sous `outputs/demo/`. Ces résultats sont conservés comme référence.

## Démonstration actuelle

La commande actuelle `python -m textocr.demo` produit un panneau synthétique `HELLO TEXT`. Le texte et le contraste ont été choisis pour que MSER groupé forme deux propositions lisibles.

Commande vérifiée sur CPU :

```powershell
& ./.venv/Scripts/python.exe -m textocr.demo --out data/demo
& ./.venv/Scripts/python.exe -m textocr.cli --image data/demo/demo_sign.png --out outputs/demo_soutenance --preprocess none --detector mser_grouped --psm 8
```

Résultat réel observé : 2 zones détectées et transcrites `HELLO` et `TEXT`. L’image annotée et le JSON sont sous `outputs/demo_soutenance/`. C’est un test de fonctionnement logiciel sur une image synthétique, pas une mesure de généralisation. La suite comporte 15 tests unitaires, sans mesurer la qualité OCR sur des scènes naturelles.
