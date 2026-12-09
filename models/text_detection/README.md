# Détecteur de texte appris (v3)

- Fichier : `text_detection_en_ppocrv3_2023may.onnx` (2 423 490 octets)
- SHA256 : `03f550c6b406fda8bf54bd8327815f6c7e2edd98cea02348c93d879254366587`
- Source : dépôt officiel OpenCV Zoo, `models/text_detection_ppocr/`
  https://github.com/opencv/opencv_zoo/tree/main/models/text_detection_ppocr
- Modèle : PP-OCRv3 (PaddleOCR), détecteur DB (Differentiable Binarization), anglais, converti en ONNX par OpenCV Zoo.
- Licence indiquée par OpenCV Zoo pour ce modèle : Apache-2.0.
- Utilisation : `cv2.dnn.TextDetectionModel_DB` (OpenCV ≥ 4.5), CPU, aucune bibliothèque Python supplémentaire.

Le projet n’a pas entraîné ni modifié ce modèle ; il sert uniquement à localiser les zones de texte. La lecture reste faite par Tesseract.

Pour le retélécharger :

```powershell
curl.exe -L -o models\text_detection\text_detection_en_ppocrv3_2023may.onnx https://github.com/opencv/opencv_zoo/raw/main/models/text_detection_ppocr/text_detection_en_ppocrv3_2023may.onnx
certutil -hashfile models\text_detection\text_detection_en_ppocrv3_2023may.onnx SHA256
```
