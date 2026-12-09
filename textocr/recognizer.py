"""Tesseract OCR wrapper with actionable dependency checks."""
import shutil
from pathlib import Path
import cv2
import pytesseract
from pytesseract import Output
from .detector import Detection


PROJECT_TESSDATA = Path(__file__).resolve().parents[1] / "models" / "tessdata"


def _tessdata_config() -> str:
    """Prefer language data shipped with the project, when present."""
    if (PROJECT_TESSDATA / "eng.traineddata").is_file():
        # pytesseract preserves quotes in Windows config strings; forward slashes
        # work with the current project path and avoid passing literal quotes.
        return f"--tessdata-dir {PROJECT_TESSDATA.as_posix()}"
    return ""


def configure_tesseract(command: str | None = None) -> None:
    if command:
        pytesseract.pytesseract.tesseract_cmd = command
    elif shutil.which("tesseract"):
        pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")
    else:
        # Common Windows installation location; winget's package does not
        # always refresh PATH in already-open terminals.
        candidates = [Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
                      Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe")]
        found = next((candidate for candidate in candidates if candidate.is_file()), None)
        if found:
            pytesseract.pytesseract.tesseract_cmd = str(found)
        else:
            raise RuntimeError("Tesseract introuvable. Installez-le, ajoutez-le au PATH, ou passez --tesseract-cmd.")
    try:
        version = pytesseract.get_tesseract_version()
    except (pytesseract.TesseractNotFoundError, OSError) as exc:
        raise RuntimeError(f"Tesseract est configuré mais ne démarre pas : {exc}") from exc
    if not version:
        raise RuntimeError("Impossible de lire la version de Tesseract.")


def available_languages() -> list[str]:
    """Return language codes available to the configured Tesseract binary."""
    configure_tesseract()
    return sorted(pytesseract.get_languages(config=_tessdata_config()))


def _prepare_crop(crop, preprocess="none"):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop.copy()
    if preprocess == "adaptive":
        short_side = min(gray.shape[:2])
        block_size = min(31, short_side if short_side % 2 else short_side - 1)
        if block_size >= 3:
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            gray = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, block_size, 7,
            )
        else:
            _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    elif preprocess != "none":
        raise ValueError(f"Mode de prétraitement inconnu : {preprocess}")

    # Small scene-text crops are often only a few pixels high. Enlarge on CPU;
    # do not fabricate a white border around scene crops, which added strokes in
    # the synthetic and badge controls. The proposal itself already has margins.
    return cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)


def recognize(image, bbox, lang="eng", psm=7, *, preprocess="none", ocr_mode="legacy"):
    x, y, w, h = bbox
    crop = image[y:y+h, x:x+w]
    if crop.size == 0:
        return "", None
    if ocr_mode == "enhanced":
        crop = _prepare_crop(crop, preprocess)
    elif ocr_mode != "legacy":
        raise ValueError(f"Mode OCR inconnu : {ocr_mode}")
    config = f"--oem 3 --psm {int(psm)} {_tessdata_config()}".strip()
    data = pytesseract.image_to_data(crop, lang=lang, config=config, output_type=Output.DICT)
    words, confidences = [], []
    for word, conf in zip(data["text"], data["conf"]):
        word = word.strip()
        try: confidence = float(conf)
        except (TypeError, ValueError): confidence = -1
        if word and confidence >= 0:
            words.append(word); confidences.append(confidence)
    return " ".join(words), (sum(confidences) / len(confidences) if confidences else None)


def recognize_page(image, lang="eng", psm=11, *, preprocess="none", min_confidence=60.0,
                   min_height=8, ignore_symbol_only=False):
    """Use Tesseract's page layout output as word detections and OCR results.

    This CPU-only alternative needs no additional detector model. The confidence
    and size filters are conservative proposal filters, not correctness scores.
    """
    if image is None or image.size == 0:
        raise ValueError("Image vide ou invalide")
    page = image.copy()
    if preprocess == "adaptive":
        # Keep original page dimensions so returned word boxes remain aligned.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
        short_side = min(gray.shape[:2])
        block_size = min(31, short_side if short_side % 2 else short_side - 1)
        if block_size >= 3:
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            page = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, block_size, 7)
        else:
            _, page = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    elif preprocess != "none":
        raise ValueError(f"Mode de prétraitement inconnu : {preprocess}")

    data = pytesseract.image_to_data(
        page, lang=lang, config=f"--oem 3 --psm {int(psm)} {_tessdata_config()}".strip(),
        output_type=Output.DICT,
    )
    height, width = image.shape[:2]
    detections = []
    for i, word in enumerate(data["text"]):
        word = word.strip()
        try:
            confidence = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        # Punctuation and symbol-only fragments (for example "©...") are not
        # useful OCR words and can otherwise win the automatic confidence
        # heuristic on logos, icons, or decorative illustrations.
        symbol_only = not any(character.isalnum() for character in word)
        if (int(data["level"][i]) != 5 or not word
                or (ignore_symbol_only and symbol_only)
                or confidence < min_confidence):
            continue
        x, y, w, h = (int(data[key][i]) for key in ("left", "top", "width", "height"))
        if w <= 0 or h < min_height or x < 0 or y < 0 or x + w > width or y + h > height:
            continue
        detections.append(Detection((x, y, w, h), confidence, word))
    return detections


def recognize_page_auto(image, lang="auto", *, preprocess="none",
                        min_height=8, psm_choices=(6, 11)):
    """Compare English/French models and PSM 6/11 automatically.

    The selector is a CPU-only heuristic: it favors more confidently read
    characters and words. It enlarges ordinary-sized images before OCR and
    maps the resulting boxes back to the source resolution. This is a
    convenience for choosing a starting result, not a measure of correctness.
    """
    # Small scene text often benefits from a modest enlargement. Limit it to
    # ordinary image sizes so a large upload does not multiply memory use.
    height, width = image.shape[:2]
    scale = 2.0 if max(height, width) <= 1600 else 1.0
    work_image = (cv2.resize(image, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC)
                  if scale != 1.0 else image)
    languages = ("eng", "fra") if lang == "auto" else (lang,)
    candidates = []
    for candidate_lang in languages:
        for psm in psm_choices:
            detections = recognize_page(
                work_image, lang=candidate_lang, psm=psm, preprocess=preprocess,
                # Keep the conservative word-confidence floor for displayed
                # boxes; the earlier zero threshold flooded busy photos with
                # low-confidence fragments.
                min_confidence=60.0, min_height=min_height,
                ignore_symbol_only=True,
            )
            # An illustration can make Tesseract report short fragments from
            # icons or flag shapes (e.g. "Eh" and "4"). Do not present a
            # candidate as text unless it contains at least one word-like
            # anchor of three alphabetic characters. Keep short words when
            # they occur alongside a longer word, e.g. "I am happy".
            has_word_anchor = any(
                sum(character.isalpha() for character in d.text) >= 3
                for d in detections
            )
            if not has_word_anchor:
                detections = []
            if scale != 1.0:
                restored = []
                for d in detections:
                    x, y, w, h = d.bbox
                    x0, y0 = round(x / scale), round(y / scale)
                    x1, y1 = round((x + w) / scale), round((y + h) / scale)
                    x0, y0 = max(0, x0), max(0, y0)
                    x1, y1 = min(width, x1), min(height, y1)
                    if x1 > x0 and y1 > y0:
                        restored.append(Detection((x0, y0, x1 - x0, y1 - y0),
                                                  d.score, d.text))
                detections = restored
            score = sum(
                (max(0.0, min(float(d.score), 100.0)) / 100.0)
                * (1.0 + min(len(d.text), 12) / 4.0)
                for d in detections if d.text and d.score is not None
            )
            candidates.append({
                "language": candidate_lang,
                "psm": psm,
                "score": round(score, 3),
                "word_count": len(detections),
                "character_count": sum(len(d.text) for d in detections if d.text),
                "detections": detections,
            })

    # On ties prefer English (the ICDAR/scene-text default), then PSM 11. Keep
    # candidate diagnostics so the choice is explainable in the UI.
    selected = max(
        candidates,
        key=lambda item: (item["score"], item["language"] == "eng", item["psm"] == 11),
    )
    summary = [
        {key: value for key, value in candidate.items() if key != "detections"}
        for candidate in candidates
    ]
    return selected["detections"], selected["psm"], selected["language"], summary
