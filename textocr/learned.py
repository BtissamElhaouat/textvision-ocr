"""Learned text detector (DB, PP-OCRv3 English, ONNX via OpenCV DNN) + Tesseract.

The detector is a pretrained model from OpenCV Zoo (Apache-2.0), see
models/text_detection/README.md. It runs on CPU through cv2.dnn and needs no
additional Python package. Tesseract still reads the text: every detected
region is rectified with a perspective transform, enlarged when small, read as
one line (PSM 7), and Tesseract's word boxes are mapped back to the image.
Thresholds are chosen on the validation split only (docs/amelioration_v3.md).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from .detector import Detection
from .recognizer import _tessdata_config

MODEL_PATH = (Path(__file__).resolve().parents[1] / "models" / "text_detection"
              / "text_detection_en_ppocrv3_2023may.onnx")
MODEL_SHA256 = "03f550c6b406fda8bf54bd8327815f6c7e2edd98cea02348c93d879254366587"
MEAN = (122.67891434, 116.66876762, 104.00698793)
DEFAULT_INPUT = 736          # long side given to the network, multiple of 32
BINARY_THRESHOLD = 0.3
POLYGON_THRESHOLD = 0.5
UNCLIP_RATIO = 2.0
TARGET_LINE_HEIGHT = 48      # rectified crops are enlarged to about this height


@lru_cache(maxsize=4)
def _model(input_w: int, input_h: int):
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Modèle de détection introuvable : {MODEL_PATH}. "
            "Voir models/text_detection/README.md pour le télécharger.")
    model = cv2.dnn.TextDetectionModel_DB(str(MODEL_PATH))
    model.setBinaryThreshold(BINARY_THRESHOLD).setPolygonThreshold(POLYGON_THRESHOLD)
    model.setMaxCandidates(200).setUnclipRatio(UNCLIP_RATIO)
    model.setInputParams(1.0 / 255.0, (input_w, input_h), MEAN)
    return model


def _input_size(image, long_side):
    """Keep the aspect ratio; both sides are multiples of 32."""
    h, w = image.shape[:2]
    scale = long_side / float(max(h, w))
    return (max(32, int(round(w * scale / 32)) * 32), max(32, int(round(h * scale / 32)) * 32))


def detect_regions(image, long_side=DEFAULT_INPUT):
    """Return text-region quadrilaterals (4x2 float arrays, image coordinates)."""
    if image is None or image.size == 0:
        raise ValueError("Image vide ou invalide")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    quads, _scores = _model(*_input_size(image, long_side)).detect(image)
    return [np.array(q, dtype=np.float32).reshape(4, 2) for q in quads]


def _order(quad):
    """Order points: top-left, top-right, bottom-right, bottom-left."""
    s = quad.sum(axis=1)
    d = np.diff(quad, axis=1).ravel()
    return np.array([quad[np.argmin(s)], quad[np.argmin(d)], quad[np.argmax(s)], quad[np.argmax(d)]],
                    dtype=np.float32)


def rectify(image, quad):
    """Perspective-rectified, enlarged crop and the inverse homography."""
    q = _order(quad)
    width = max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2]))
    height = max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2]))
    if width < 4 or height < 4:
        return None, None
    scale = max(1.0, TARGET_LINE_HEIGHT / height)
    out_w, out_h = int(round(width * scale)), int(round(height * scale))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    # The detector can return a degenerate region (e.g. three collinear
    # points); such a region cannot be rectified and is skipped.
    if abs(cv2.contourArea(q)) < 4 or len({tuple(np.round(p, 1)) for p in q}) < 4:
        return None, None
    try:
        forward = cv2.getPerspectiveTransform(q, dst)
        inverse = np.linalg.inv(forward)
    except (cv2.error, np.linalg.LinAlgError):
        return None, None
    crop = cv2.warpPerspective(image, forward, (out_w, out_h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    return crop, inverse


def read_line(crop, lang):
    """Tesseract words of one rectified line: [(x, y, w, h, conf, text)]."""
    data = pytesseract.image_to_data(crop, lang=lang, output_type=Output.DICT,
                                     config=f"--oem 3 --psm 7 {_tessdata_config()}".strip())
    words = []
    for i, text in enumerate(data["text"]):
        text = text.strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if int(data["level"][i]) == 5 and text and conf >= 0:
            words.append((int(data["left"][i]), int(data["top"][i]), int(data["width"][i]),
                          int(data["height"][i]), conf, text))
    return words


def map_box(inverse, box, image_shape):
    """Map a crop-space rectangle back to an axis-aligned image rectangle."""
    x, y, w, h = box
    pts = np.array([[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pts, inverse).reshape(4, 2)
    height, width = image_shape[:2]
    x0, y0 = max(0, int(np.floor(mapped[:, 0].min()))), max(0, int(np.floor(mapped[:, 1].min())))
    x1, y1 = min(width, int(np.ceil(mapped[:, 0].max()))), min(height, int(np.ceil(mapped[:, 1].max())))
    return (x0, y0, x1 - x0, y1 - y0) if x1 > x0 and y1 > y0 else None


def read_regions(image, quads, languages=("eng", "fra")):
    """For each region, read it with every language and keep, per region, the
    language whose words have the highest mean confidence.

    Returns a list of regions: {"quad", "language", "words": [Detection]}.
    """
    regions = []
    for quad in quads:
        crop, inverse = rectify(image, quad)
        if crop is None:
            continue
        best = None
        for lang in languages:
            words = read_line(crop, lang)
            mean = sum(w[4] for w in words) / len(words) if words else -1
            if best is None or mean > best[0]:
                best = (mean, lang, words)
        detections = []
        for x, y, w, h, conf, text in best[2]:
            box = map_box(inverse, (x, y, w, h), image.shape)
            if box:
                detections.append(Detection(box, conf, text))
        regions.append({"quad": quad.tolist(), "language": best[1], "words": detections})
    return regions


# Frozen on the validation split (60 ICDAR images), see docs/amelioration_v3.md.
INPUT_UPSCALE = 1.25
INPUT_MIN_SIDE, INPUT_MAX_SIDE = 1280, 1920
MIN_WORD_CONFIDENCE = 0.0   # no Tesseract-confidence floor (best F1 on validation)
ANCHOR_ALNUM = 3            # a short word is kept only in a line with a >= 3-character word


def network_long_side(image) -> int:
    long_side = INPUT_UPSCALE * max(image.shape[:2])
    long_side = min(INPUT_MAX_SIDE, max(INPUT_MIN_SIDE, long_side))
    return int(round(long_side / 32)) * 32


def _alnum(text):
    return sum(character.isalnum() for character in text)


def filter_line(words):
    """Drop symbol-only words; keep short words only next to a real word."""
    words = [w for w in words if _alnum(w.text) >= 1 and (w.score or 0) >= MIN_WORD_CONFIDENCE]
    if not any(_alnum(w.text) >= ANCHOR_ALNUM for w in words):
        return []
    return words


def recognize_learned(image, languages=("eng", "fra")):
    """DB detection + Tesseract line reading. Returns (detections, diagnostics)."""
    if image is None or image.size == 0:
        raise ValueError("Image vide ou invalide")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    long_side = network_long_side(image)
    regions = read_regions(image, detect_regions(image, long_side), languages)
    lines = []
    for region in regions:
        kept = filter_line(region["words"])
        if kept:
            quad = np.array(region["quad"])
            lines.append((quad[:, 1].min(), quad[:, 0].min(), quad[:, 1].max() - quad[:, 1].min(), kept))
    # Reading order: lines top to bottom (same row if vertical centres are close), then left to right.
    lines.sort(key=lambda line: (line[0], line[1]))
    rows = []
    for line in lines:
        centre = line[0] + line[2] / 2
        for row in rows:
            ref = row[0]
            if abs(centre - (ref[0] + ref[2] / 2)) <= max(ref[2], line[2]) / 2:
                row.append(line)
                break
        else:
            rows.append([line])
    detections = [w for row in rows for line in sorted(row, key=lambda l: l[1])
                  for w in sorted(line[3], key=lambda d: d.bbox[0])]
    diagnostics = {
        "detector_model": MODEL_PATH.name,
        "network_long_side": long_side,
        "regions": len(regions),
        "regions_kept": len(lines),
        "languages_per_region": [r["language"] for r in regions],
        "rules": {"ocr": "Tesseract PSM 7 per rectified region, eng or fra by mean confidence",
                  "min_word_confidence": MIN_WORD_CONFIDENCE,
                  "short_word_rule": f"kept only in a line containing a word with >= {ANCHOR_ALNUM} alphanumeric characters"},
    }
    return detections, diagnostics
