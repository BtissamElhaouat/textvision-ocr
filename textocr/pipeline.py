"""Pipeline orchestration and artifact writing."""
import json
from pathlib import Path
import cv2
from .detector import (detect_text, detect_text_connected_components,
                       detect_text_mser_grouped)
from .recognizer import recognize, recognize_page, recognize_page_auto
from .hybrid import recognize_hybrid
from .learned import recognize_learned


DETECTORS={
    "mser_baseline": detect_text,
    "mser_grouped": detect_text_mser_grouped,
    "connected_components": detect_text_connected_components,
    # Tesseract page layout returns both word boxes and OCR text.
    "tesseract_page": None,
    # Automatic web workflow: full-page OCR and automatic PSM choice.
    "auto": None,
    # v2: multi-pass Tesseract voting + OCR-verified MSER grouped boxes.
    "hybrid": None,
    # v3: learned DB text detector (OpenCV DNN, CPU) + Tesseract line reading.
    "learned": None,
}


def run(image_path, output_dir, preprocess="none", lang="eng", min_area=60,
        max_area=12000, psm=7, detector="mser_baseline", recognition=True,
        ocr_mode="legacy"):
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Impossible de lire l’image : {image_path}")
    if preprocess not in ("none", "adaptive"):
        raise ValueError(f"Mode de prétraitement inconnu : {preprocess}")
    if detector not in DETECTORS:
        raise ValueError(f"Détecteur inconnu : {detector}")
    requested_detector = detector
    requested_psm = psm
    requested_language = lang
    hybrid_diagnostics = None
    learned_diagnostics = None
    if detector == "learned":
        if not recognition:
            raise ValueError("learned utilise l’OCR pour lire les zones ; retirez --detection-only.")
        boxes, learned_diagnostics = recognize_learned(image)
        lang, psm = "eng+fra", "7 par zone détectée"
        ocr_mode_used = "db_detector_v3"
    elif detector == "hybrid":
        if not recognition:
            raise ValueError("hybrid utilise l’OCR pour valider les mots ; retirez --detection-only.")
        boxes, hybrid_diagnostics = recognize_hybrid(image)
        lang, psm = "eng+fra", "6/11 page + 8 boîtes MSER"
        ocr_mode_used = "hybrid_vote_v2"
    elif detector == "auto":
        detector = "tesseract_page"
        if psm == "auto":
            lang = lang or "eng+fra"
    if detector in ("hybrid", "learned"):
        pass
    elif detector == "tesseract_page":
        if not recognition:
            raise ValueError("tesseract_page utilise l’OCR pour localiser les mots ; retirez --detection-only.")
        # PSM 7/8 assume one line/word and are unsuitable for full pages.
        if psm != "auto" and psm not in (6, 11):
            psm = 11
        # Automatic mode compares English/French and/or block/sparse layouts.
        if psm == "auto" or lang == "auto":
            psm_choices = (6, 11) if psm == "auto" else (psm,)
            boxes, psm, lang, psm_candidates = recognize_page_auto(
                image, lang=lang, preprocess=preprocess, psm_choices=psm_choices,
            )
            ocr_mode_used = "page_layout_auto"
        else:
            boxes = recognize_page(image, lang=lang, psm=psm, preprocess=preprocess)
            psm_candidates = None
            ocr_mode_used = "page_layout"
    else:
        # MSER consumes grayscale internally and connected components performs
        # its own Otsu threshold. Feeding both a second adaptive binary image was
        # the source of duplicate thresholding and fragmented proposals.
        # Automatic language on a manually selected OpenCV detector uses the
        # combined installed dictionary; page-level auto can compare eng/fra.
        if lang == "auto":
            lang = "eng+fra"
        boxes = DETECTORS[detector](image, min_area=min_area, max_area=max_area)
        if psm == "auto":
            psm = 8
        ocr_mode_used = ocr_mode
    if recognition and detector not in ("tesseract_page", "hybrid", "learned"):
        for d in boxes:
            d.text, d.score = recognize(image, d.bbox, lang=lang, psm=psm,
                                        preprocess=preprocess, ocr_mode=ocr_mode)
    annotated = image.copy()
    for d in boxes:
        x, y, w, h = d.bbox
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (40, 210, 40), 2)
        label = d.text[:50] if d.text else "[illisible]"
        cv2.putText(annotated, label, (x, max(18, y-5)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1, cv2.LINE_AA)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    suffix = "_enhanced" if ocr_mode_used == "enhanced" else ""
    stem = image_path.stem + "_" + detector + "_" + preprocess + suffix
    image_out = out / f"{stem}_annotated.jpg"
    if not cv2.imwrite(str(image_out), annotated):
        raise OSError(f"Impossible d’écrire {image_out}")
    payload = {"image": str(image_path), "preprocessing": preprocess,
               "detector": detector, "ocr": "Tesseract" if recognition else None,
               "requested_detector": requested_detector,
               "ocr_mode": ocr_mode_used,
               "recognition_enabled": recognition,
               "language": lang, "requested_language": requested_language,
               "psm": psm, "requested_psm": requested_psm,
               "psm_candidates": psm_candidates if detector == "tesseract_page" else None,
               "hybrid_diagnostics": hybrid_diagnostics,
               "learned_diagnostics": learned_diagnostics,
               "mser_min_area": min_area,
               "mser_max_area": max_area,
               "preprocessing_note": "applied to OCR input; OpenCV detectors use the original image",
               "tesseract_page_filters": ({"min_confidence": 60, "min_box_height": 8}
                                           if detector == "tesseract_page" else None),
               "detections": [{"bbox": list(d.bbox), "text": d.text,
               "confidence": d.score} for d in boxes], "count": len(boxes)}
    json_out = out / f"{stem}_results.json"
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
