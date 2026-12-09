"""Local Flask interface for the existing text detection and OCR pipeline."""
from __future__ import annotations

import base64
import io
import json
import os
import secrets
import socket
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, render_template, request, send_file, session
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from .pipeline import DETECTORS, run
from .recognizer import available_languages, configure_tesseract


app = Flask(__name__)
app.secret_key = os.environ.get("TEXTOCR_SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DETECTOR_LABELS = {
    "learned": "Détecteur appris v3 · DB (OpenCV DNN, CPU) + lecture Tesseract",
    "hybrid": "Hybride v2 · vote de 6 lectures Tesseract + boîtes MSER vérifiées",
    "auto": "Automatique v1 · une seule sortie Tesseract choisie (eng/fra, PSM 6/11)",
    "mser_baseline": "MSER baseline",
    "mser_grouped": "MSER groupé",
    "connected_components": "Composantes connexes (Otsu)",
    "tesseract_page": "Tesseract sur page entière (PSM 11 recommandé)",
}
LANGUAGE_LABELS = {
    "auto": "Automatique · anglais ou français",
    "eng": "Anglais",
    "fra": "Français",
    "eng+fra": "Anglais + français",
}
RESULT_CACHE: dict[str, dict] = {}
CACHE_LOCK = threading.Lock()
CACHE_TTL_SECONDS = 60 * 60
MAX_CACHED_RESULTS = 8


def _image_data_uri(data: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _format_detections(payload: dict) -> list[dict]:
    rows = []
    for index, detection in enumerate(payload.get("detections", []), start=1):
        x, y, width, height = detection["bbox"]
        confidence = detection.get("confidence")
        rows.append({
            "index": index,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "text": detection.get("text", "").strip(),
            "confidence": f"{confidence:.1f} / 100" if confidence is not None else "Non disponible",
        })
    return rows


def _prune_cache() -> None:
    now = time.time()
    with CACHE_LOCK:
        expired = [key for key, value in RESULT_CACHE.items()
                   if now - value["created_at"] > CACHE_TTL_SECONDS]
        for key in expired:
            RESULT_CACHE.pop(key, None)
        while len(RESULT_CACHE) >= MAX_CACHED_RESULTS:
            oldest = min(RESULT_CACHE, key=lambda key: RESULT_CACHE[key]["created_at"])
            RESULT_CACHE.pop(oldest, None)


def _page(error: str | None = None, result: dict | None = None,
          detector: str = "learned", preprocess: str = "none", psm: int | str = "auto",
          language: str = "auto"):
    return render_template(
        "index.html",
        error=error,
        result=result,
        detectors=DETECTOR_LABELS,
        selected_detector=detector,
        selected_preprocess=preprocess,
        selected_psm=psm,
        languages=LANGUAGE_LABELS,
        selected_language=language,
    )


@app.get("/")
def index():
    return _page()


@app.post("/analyze")
def analyze():
    detector = request.form.get("detector", "learned")
    preprocess = "adaptive" if request.form.get("preprocess") == "adaptive" else "none"
    language = request.form.get("language", "auto")
    psm_value = request.form.get("psm", "auto")
    if psm_value == "auto":
        psm: int | str = "auto"
    else:
        try:
            psm = int(psm_value)
        except (TypeError, ValueError):
            psm = "auto"

    def error(message: str):
        return _page(message, detector=detector, preprocess=preprocess, psm=psm,
                     language=language)

    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return error("Choisis une image JPG, JPEG ou PNG avant de lancer l’analyse.")
    suffix = Path(uploaded.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return error("Format non accepté. Sélectionne un fichier JPG, JPEG ou PNG.")
    if detector not in DETECTORS:
        return error("Méthode de détection inconnue. Choisis une méthode dans la liste.")
    if psm != "auto" and psm not in (6, 7, 8, 11):
        psm = "auto"
    if language not in LANGUAGE_LABELS:
        return error("Langue non reconnue. Choisis anglais, français ou anglais + français.")

    image_bytes = uploaded.read()
    if not image_bytes:
        return error("Le fichier est vide. Choisis une autre image.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as checked_image:
            image_format = checked_image.format
            width, height = checked_image.size
            if image_format not in {"JPEG", "PNG"}:
                return error("Le contenu du fichier n’est pas un JPG, JPEG ou PNG valide.")
            if width * height > MAX_IMAGE_PIXELS:
                return error("L’image est trop grande. Réduis-la à 25 mégapixels ou moins puis réessaie.")
            checked_image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return error("Le fichier ne contient pas une image JPG, JPEG ou PNG lisible.")

    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    try:
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        return error("Le fichier ne contient pas une image lisible. Essaie un autre JPG, JPEG ou PNG.")
    height, width = image.shape[:2]
    image_suffix = ".png" if image_format == "PNG" else ".jpg"

    try:
        configure_tesseract()
        installed_languages = set(available_languages())
        required_languages = ({"eng", "fra"} if language == "auto" or detector in ("hybrid", "learned")
                              else set(language.split("+")))
        missing_languages = required_languages - installed_languages
        if missing_languages:
            return error("Données Tesseract manquantes pour : " + ", ".join(sorted(missing_languages))
                         + ". Vérifie models\\tessdata ou les données de langue de Tesseract.")
        with tempfile.TemporaryDirectory(prefix="textocr_web_") as temporary:
            temp_dir = Path(temporary)
            image_path = temp_dir / f"upload{image_suffix}"
            image_path.write_bytes(image_bytes)
            output_dir = temp_dir / "results"
            payload = run(
                image_path=image_path,
                output_dir=output_dir,
                preprocess=preprocess,
                lang=language,
                psm=psm,
                detector=detector,
                # The tuning split showed no aggregate CER/WER gain from 2x
                # crops, so keep the faster legacy crop mode as the default.
                ocr_mode="legacy",
            )
            psm = payload["psm"]
            annotated_path = next(output_dir.glob("*_annotated.jpg"))
            annotated_bytes = annotated_path.read_bytes()
    except (RuntimeError, OSError, ValueError, cv2.error, ModuleNotFoundError) as exc:
        message = str(exc)
        if "Tesseract introuvable" in message:
            message += " Installe Tesseract OCR, puis redémarre la plateforme."
        return error(f"L’analyse n’a pas pu aboutir : {message}")

    payload["image"] = secure_filename(Path(uploaded.filename).name) or "image"
    payload["image_size"] = {"width": width, "height": height}
    json_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    detections = _format_detections(payload)
    recognized_text = "\n".join(
        row["text"] for row in detections if row["text"]
    ) or "Aucun texte reconnu."
    text_report = [
        f"Image : {payload['image']}",
        f"Détecteur : {DETECTOR_LABELS[detector]}",
        f"Prétraitement : {preprocess}",
        f"Langue Tesseract : {LANGUAGE_LABELS[payload['language']]}"
        + (" (choisie automatiquement)" if payload.get("requested_language") == "auto" else ""),
        f"Tesseract : "
        + (f"PSM choisi automatiquement : {psm}" if payload.get("requested_psm") == "auto"
           else f"PSM {psm}"),
        f"Zones détectées : {payload['count']}",
        "",
    ]
    if payload.get("psm_candidates"):
        text_report.append("Comparaison automatique des options OCR : " + "; ".join(
            f"{item['language']} / PSM {item['psm']} score heuristique={item['score']}, "
            f"{item['word_count']} mot(s), {item['character_count']} caractère(s)"
            for item in payload["psm_candidates"]
        ))
        text_report.append("")
    if payload.get("hybrid_diagnostics"):
        diag = payload["hybrid_diagnostics"]
        text_report.append(
            "Hybride v2 : " + "; ".join(
                f"{item['language']} PSM {item['psm']} échelle {item['scale']} : {item['word_count']} mot(s)"
                for item in diag["page_passes"])
            + f". Mots confirmés par au moins 2 lectures identiques : {diag['voted_page_words']}"
            + f" ; boîtes MSER vérifiées : {diag['verified_mser_words']} ; total : {diag['merged_words']}.")
        text_report.append("")
    if payload.get("learned_diagnostics"):
        diag = payload["learned_diagnostics"]
        text_report.append(
            f"Détecteur appris v3 : {diag['regions']} zone(s) proposée(s) par le modèle DB "
            f"(entrée {diag['network_long_side']} px), {diag['regions_kept']} gardée(s) après lecture Tesseract.")
        text_report.append("")
    if not detections:
        text_report.append("Aucun texte détecté.")
    else:
        for row in detections:
            text_report.append(
                f"Zone {row['index']} | x={row['x']}, y={row['y']}, "
                f"largeur={row['width']}, hauteur={row['height']} | "
                f"confiance Tesseract={row['confidence']} | texte={row['text'] or '[vide]'}"
            )
    text_bytes = "\n".join(text_report).encode("utf-8")

    result_id = secrets.token_urlsafe(24)
    _prune_cache()
    with CACHE_LOCK:
        RESULT_CACHE[result_id] = {
            "created_at": time.time(),
            "filename": secure_filename(Path(uploaded.filename).stem) or "image",
            "annotated": annotated_bytes,
            "json": json_bytes,
            "text": text_bytes,
        }
    session["result_id"] = result_id
    result = {
        "filename": payload["image"],
        "original_uri": _image_data_uri(image_bytes, "image/png" if image_format == "PNG" else "image/jpeg"),
        "annotated_uri": _image_data_uri(annotated_bytes, "image/jpeg"),
        "detections": detections,
        "recognized_text": recognized_text,
        "count": payload["count"],
        "detector": DETECTOR_LABELS[detector],
        "preprocess": preprocess,
        "psm": psm,
        "psm_display": (f"PSM {psm} choisi automatiquement"
                        if payload.get("requested_psm") == "auto" else f"PSM {psm}"),
        "language_display": (
            f"Langue {LANGUAGE_LABELS[payload['language']]} choisie automatiquement"
            if payload.get("requested_language") == "auto"
            else LANGUAGE_LABELS[payload["language"]]
        ),
        "language": payload["language"],
        "download_id": result_id,
    }
    return _page(result=result, detector=detector, preprocess=preprocess, psm=psm,
                 language=language)


@app.errorhandler(413)
def too_large(_exc):
    return _page("Le fichier dépasse la limite de 15 Mo. Réduis sa taille puis réessaie."), 413


@app.get("/download/<result_id>/<kind>")
def download(result_id: str, kind: str):
    if kind not in {"annotated", "json", "text"}:
        abort(404)
    if session.get("result_id") != result_id:
        abort(404)
    with CACHE_LOCK:
        item = RESULT_CACHE.get(result_id)
        if item is not None and time.time() - item["created_at"] > CACHE_TTL_SECONDS:
            RESULT_CACHE.pop(result_id, None)
            item = None
    if item is None:
        abort(404)
    files = {
        "annotated": (item["annotated"], "image/jpeg", f"{item['filename']}_annotee.jpg"),
        "json": (item["json"], "application/json; charset=utf-8", f"{item['filename']}_resultats.json"),
        "text": (item["text"], "text/plain; charset=utf-8", f"{item['filename']}_resultats.txt"),
    }
    data, mimetype, download_name = files[kind]
    return send_file(io.BytesIO(data), mimetype=mimetype, as_attachment=True,
                     download_name=download_name, max_age=0)


if __name__ == "__main__":
    try:
        requested_port = int(os.environ.get("TEXTOCR_PORT", "5000"))
    except ValueError:
        requested_port = 5000
    selected_port = None
    for candidate in range(requested_port, requested_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            selected_port = candidate
            break
    if selected_port is None:
        raise RuntimeError("Aucun port local libre trouvé dans la plage configurée.")
    if selected_port != requested_port:
        print(f"Le port {requested_port} est déjà utilisé ; TextVision utilisera le port {selected_port}.", flush=True)
    print(f"TextVision est disponible sur http://127.0.0.1:{selected_port}", flush=True)
    app.run(host="127.0.0.1", port=selected_port, debug=False)
