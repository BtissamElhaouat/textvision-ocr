@echo off
rem Evaluation locale v2 (ICDAR 2015 Task 4.1, images d'entrainement).
rem Usage : evaluer_v2.bat test        -> 100 images de test v2 (7 methodes)
rem         evaluer_v2.bat test3       -> 100 images de test v3, jamais utilisees avant v3 (7 methodes)
rem         evaluer_v2.bat holdout     -> ancien holdout quality_holdout100 (auto et hybride)
rem         evaluer_v2.bat validation  -> 60 images de validation v2 (auto et hybride)
rem Scores locaux (rectangles, IoU 0,5) : ce ne sont pas des scores officiels ICDAR.
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv\Scripts\python.exe"
set "WORKERS=4"

if /I "%~1"=="test" (
    set "IDS=data\icdar\v2_test100.txt"
    set "OUT=outputs\v2_test100"
    set "METHODS=mser_baseline mser_grouped connected_components tesseract_page auto hybrid learned"
) else if /I "%~1"=="test3" (
    set "IDS=data\icdar\v3_test100.txt"
    set "OUT=outputs\v3_test100"
    set "METHODS=mser_baseline mser_grouped connected_components tesseract_page auto hybrid learned"
) else if /I "%~1"=="holdout" (
    set "IDS=data\icdar\quality_holdout100.txt"
    set "OUT=outputs\v2_quality_holdout100"
    set "METHODS=auto hybrid learned"
) else if /I "%~1"=="validation" (
    set "IDS=data\icdar\v2_validation60.txt"
    set "OUT=outputs\v2_validation60"
    set "METHODS=auto hybrid learned"
) else (
    echo Usage : evaluer_v2.bat test ^| test3 ^| holdout ^| validation
    exit /b 1
)

for %%M in (%METHODS%) do call :one %%M || goto :failed
"%PYTHON%" -m textocr.summarize_v2 "%OUT%"
exit /b 0

:one
set "M=%1"
set "ARGS=--detector %M% --preprocess none --lang eng --psm 8 --ocr-mode legacy"
if "%M%"=="tesseract_page" set "ARGS=--detector tesseract_page --preprocess none --lang eng --psm 11"
if "%M%"=="auto" set "ARGS=--detector auto --preprocess none --lang auto --psm auto"
if "%M%"=="hybrid" set "ARGS=--detector hybrid --preprocess none --lang auto --psm auto"
if "%M%"=="learned" set "ARGS=--detector learned --preprocess none --lang auto --psm auto"
echo === %M% ===
"%PYTHON%" -m textocr.batch --images data\icdar\images --id-list %IDS% --out %OUT%\%M% --workers %WORKERS% %ARGS% > "%OUT%_%M%_batch.log" 2>&1 || exit /b 1
"%PYTHON%" -m textocr.evaluate --images data\icdar\images --ground-truth data\icdar\annotations --id-list %IDS% --results %OUT%\%M% --out %OUT%\%M%_evaluation_local.json --iou 0.5 > nul || exit /b 1
exit /b 0

:failed
echo Une etape a echoue.
exit /b 1
