# Tesseract language data

The application uses `eng.traineddata` and `fra.traineddata` from this folder
when present. They let the project use English and French without changing the
system-wide Tesseract installation.

- `fra.traineddata`: Tesseract `tessdata_fast`, downloaded from the official
  `tesseract-ocr/tessdata_fast` repository on 2026-12-09. SHA-256:
  `CED037562E8C80C13122DECE28DD477D399AF80911A28791A66A63AC1E3445CA`.
- `eng.traineddata`: copied from the local Tesseract 5.4.0 installation at
  `C:\Program Files\Tesseract-OCR\tessdata`. SHA-256:
  `7D4322BD2A7749724879683FC3912CB542F19906C83BCC1A52132556427170B2`.

The upstream `tessdata_fast` models are Apache-2.0 licensed and target the
LSTM OCR engine used by Tesseract 4 and 5. Keep this note with the model files
if they are redistributed. The Tesseract executable itself is still required.
