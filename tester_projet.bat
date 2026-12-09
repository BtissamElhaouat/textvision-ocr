@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Environnement Python introuvable : "%PYTHON%"
    echo Cree l'environnement puis installe requirements.txt depuis le README.
    exit /b 1
)

if /I "%~1"=="icdar" goto :icdar

echo === Demonstration synthetique ===
"%PYTHON%" -m textocr.demo --out data\demo
if errorlevel 1 goto :failed

"%PYTHON%" -m textocr.cli --image data\demo\demo_sign.png --out outputs\demo_soutenance --preprocess none --detector mser_grouped --psm 8
if errorlevel 1 goto :failed

echo.
echo === Tests automatiques ===
"%PYTHON%" -m unittest discover -s tests -v
if errorlevel 1 goto :failed

echo.
echo Termine. Ouvre outputs\demo_soutenance pour voir l'image annotee et le JSON.
echo Attendu sur la demo : 2 zones, HELLO et TEXT.
echo.
echo Pour relancer l'evaluation locale ICDAR sur 100 images : tester_projet.bat icdar
exit /b 0

:icdar
echo === Evaluation locale ICDAR : holdout v2, 100 images ===
"%PYTHON%" -m textocr.batch --images data\icdar\images --id-list data\icdar\holdout100_ocr_v2.txt --out outputs\reproduced_icdar_v2\mser_grouped_psm8 --preprocess none --detector mser_grouped --psm 8
if errorlevel 1 goto :failed

"%PYTHON%" -m textocr.evaluate --images data\icdar\images --id-list data\icdar\holdout100_ocr_v2.txt --ground-truth data\icdar\annotations --results outputs\reproduced_icdar_v2\mser_grouped_psm8 --out outputs\reproduced_icdar_v2\mser_grouped_psm8\evaluation.json --iou 0.5 > nul
if errorlevel 1 goto :failed

"%PYTHON%" -c "import json; m=json.load(open(r'outputs\reproduced_icdar_v2\mser_grouped_psm8\evaluation.json',encoding='utf-8'))['summary_by_preprocessing']['none']; print('Images:',m['images'],' TP/FP/FN:',m['tp'],m['fp'],m['fn']); print('Precision / recall / F1:',*[round(m[k]*100,2) for k in ('precision_micro','recall_micro','f1_micro')]); print('CER / WER end-to-end:',round(m['cer_micro']*100,2),round(m['wer_micro']*100,2))"
if errorlevel 1 goto :failed

echo Evaluation sauvegardee dans outputs\reproduced_icdar_v2\mser_grouped_psm8\evaluation.json
echo Ce sont des scores locaux sur le jeu d'entrainement ICDAR, pas des scores officiels.
exit /b 0

:failed
echo.
echo Une etape a echoue. Lis le message d'erreur ci-dessus et verifie l'installation dans README.md.
exit /b 1
