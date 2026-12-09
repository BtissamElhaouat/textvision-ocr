@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Environnement Python introuvable : "%PYTHON%"
    echo Consulte README.md pour creer .venv et installer les dependances.
    exit /b 1
)

"%PYTHON%" -c "import cv2, flask, numpy, pytesseract, PIL" > nul 2>&1
if errorlevel 1 (
    echo Une dependance Python manque. Lance :
    echo .venv\Scripts\python.exe -m pip install -r requirements.txt
    exit /b 1
)

echo TextVision demarre en local sur le premier port libre a partir de 5000.
echo Ouvre l'adresse affichee ci-dessous dans ton navigateur.
echo Arret : Ctrl+C dans cette fenetre.
"%PYTHON%" -m textocr.webapp
if errorlevel 1 (
    echo Le serveur web n'a pas pu demarrer. Verifie le message d'erreur ci-dessus.
    exit /b 1
)
