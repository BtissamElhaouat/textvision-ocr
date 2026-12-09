"""Hybrid CPU text reader: multi-pass Tesseract voting + verified MSER boxes.

Why (validation split v2, 60 ICDAR training images, see docs/amelioration_v2.md):
- A single Tesseract pass accepts hallucinated words on pictograms, flags or
  textures. Such readings are unstable: they change with the language model,
  the page segmentation mode or the scale. A real word is more often read
  identically by several passes. Keeping only words read with the *same text*
  at the *same place* by at least two passes removed most false positives.
- Tesseract on the whole page misses small scene words that the MSER grouped
  detector does localise. Those boxes are re-read one by one (PSM 8) and kept
  only when Tesseract is confident and returns at least three alphanumeric
  characters. The two sources are merged without duplicates.

All thresholds below were frozen on the validation split before the test run.
Tesseract confidences are filters, not probabilities of correctness.
"""
from __future__ import annotations

import unicodedata
from collections import Counter

import cv2

from .detector import Detection, _rect_iou, detect_text_mser_grouped
from .evaluate import normalize
from .recognizer import recognize, recognize_page

# (language, PSM) pairs run at each scale. French PSM 6 was the weakest pass on
# validation and is not used.
PAGE_PASSES = (("eng", 6), ("eng", 11), ("fra", 11))
PAGE_MIN_CONFIDENCE = 60.0
MIN_PASS_SUPPORT = 2
CLUSTER_IOU = 0.5
MSER_MIN_CONFIDENCE = 60.0
MSER_MIN_ALNUM = 3
MERGE_IOU = 0.3
MERGE_MAX_INSIDE = 0.5  # MSER box mostly inside a kept word = fragment (e.g. "KET" in "MARKET")
MAX_UPSCALE_SIDE = 3200


def _inside_fraction(box, other) -> float:
    x, y, w, h = box
    ox, oy, ow, oh = other
    inter = max(0, min(x + w, ox + ow) - max(x, ox)) * max(0, min(y + h, oy + oh) - max(y, oy))
    return inter / max(1, w * h)


def _alnum(text: str) -> int:
    return sum(character.isalnum() for character in text)


def _scales(image) -> tuple[float, ...]:
    """1x plus a second, different view of the page.

    ICDAR validation images are 1280x720, so validation only covered (1, 2).
    For larger uploads the enlargement is capped by MAX_UPSCALE_SIDE; when no
    meaningful enlargement remains, a reduced view is used instead so that the
    two scales still differ (this branch was not measured on ICDAR).
    """
    longest = max(image.shape[:2])
    up = min(2.0, MAX_UPSCALE_SIDE / float(longest))
    return (1.0, up) if up >= 1.25 else (1.0, 0.6)


def _page_words(image, scale, lang, psm):
    height, width = image.shape[:2]
    work = (image if scale == 1.0 else cv2.resize(
        image, None, fx=scale, fy=scale,
        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA))
    words = []
    for d in recognize_page(work, lang=lang, psm=psm, min_confidence=PAGE_MIN_CONFIDENCE,
                            min_height=8, ignore_symbol_only=True):
        x, y, w, h = d.bbox
        x0, y0 = max(0, round(x / scale)), max(0, round(y / scale))
        x1, y1 = min(width, round((x + w) / scale)), min(height, round((y + h) / scale))
        if x1 > x0 and y1 > y0:
            words.append(Detection((x0, y0, x1 - x0, y1 - y0), d.score, d.text))
    return words


def _vote_key(text: str) -> str:
    """Normalised text without diacritics: the English model often drops
    accents that the French model reads, e.g. "Ecole" versus "École"."""
    decomposed = unicodedata.normalize("NFD", normalize(text))
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def reading_order(detections: list[Detection]) -> list[Detection]:
    """Sort boxes line by line (vertical overlap), then left to right."""
    lines: list[list[Detection]] = []
    for d in sorted(detections, key=lambda d: d.bbox[1] + d.bbox[3] / 2):
        cy = d.bbox[1] + d.bbox[3] / 2
        for line in lines:
            ref = line[0].bbox
            if abs(cy - (ref[1] + ref[3] / 2)) <= max(ref[3], d.bbox[3]) / 2:
                line.append(d)
                break
        else:
            lines.append([d])
    return [d for line in lines for d in sorted(line, key=lambda d: d.bbox[0])]


def vote_words(pass_outputs: dict) -> list[Detection]:
    """Keep words whose normalised text is repeated at the same place by
    at least MIN_PASS_SUPPORT distinct passes. `pass_outputs` maps a pass key
    to its list of Detection objects in source-image coordinates."""
    words = [(d, key) for key, detections in pass_outputs.items() for d in detections]
    words.sort(key=lambda item: -(item[0].score or 0))
    clusters: list[list] = []
    for item in words:
        for cluster in clusters:
            if _rect_iou(item[0].bbox, cluster[0][0].bbox) >= CLUSTER_IOU:
                cluster.append(item)
                break
        else:
            clusters.append([item])
    kept = []
    for cluster in clusters:
        text, _ = Counter(_vote_key(d.text) for d, _ in cluster).most_common(1)[0]
        agreeing = [(d, key) for d, key in cluster if _vote_key(d.text) == text]
        if len({key for _, key in agreeing}) < MIN_PASS_SUPPORT:
            continue
        # Among spellings given by at least two passes, prefer the one with
        # the most diacritics (the English model is the one that drops them).
        supported = [
            variant for variant in {normalize(d.text) for d, _ in agreeing}
            if len({key for d, key in agreeing if normalize(d.text) == variant}) >= MIN_PASS_SUPPORT
        ]
        if supported:
            variant = max(supported, key=lambda v: (len(unicodedata.normalize("NFD", v)) - len(v),
                                                    sum(normalize(d.text) == v for d, _ in agreeing)))
            agreeing = [(d, key) for d, key in agreeing if normalize(d.text) == variant]
        best = max(agreeing, key=lambda item: item[0].score or 0)[0]
        kept.append(Detection(best.bbox, best.score, best.text))
    return kept


def verified_mser_words(image) -> list[Detection]:
    kept = []
    for box in detect_text_mser_grouped(image):
        text, confidence = recognize(image, box.bbox, lang="eng", psm=8)
        if confidence is not None and confidence >= MSER_MIN_CONFIDENCE and _alnum(text) >= MSER_MIN_ALNUM:
            kept.append(Detection(box.bbox, confidence, text))
    return kept


def _drop_substring_fragments(words: list[Detection]) -> list[Detection]:
    """Drop a word lying mostly inside a longer kept word that contains its
    text, e.g. "KET" read by two enlarged passes inside "MARKET"."""
    kept = []
    for d in words:
        text = normalize(d.text)
        if not any(other is not d and _inside_fraction(d.bbox, other.bbox) >= MERGE_MAX_INSIDE
                   and len(normalize(other.text)) > len(text) and text in normalize(other.text)
                   for other in words):
            kept.append(d)
    return kept


def recognize_hybrid(image):
    """Return (detections, diagnostics) for the hybrid method."""
    if image is None or image.size == 0:
        raise ValueError("Image vide ou invalide")
    pass_outputs = {}
    for scale in _scales(image):
        for lang, psm in PAGE_PASSES:
            pass_outputs[(scale, lang, psm)] = _page_words(image, scale, lang, psm)
    voted = vote_words(pass_outputs)
    mser_words = verified_mser_words(image)
    merged = list(voted)
    for d in mser_words:
        if all(_rect_iou(d.bbox, other.bbox) < MERGE_IOU
               and _inside_fraction(d.bbox, other.bbox) < MERGE_MAX_INSIDE for other in merged):
            merged.append(d)
    merged = _drop_substring_fragments(merged)
    merged = reading_order(merged)
    diagnostics = {
        "page_passes": [
            {"scale": round(scale, 3), "language": lang, "psm": psm,
             "word_count": len(words)}
            for (scale, lang, psm), words in pass_outputs.items()
        ],
        "voted_page_words": len(voted),
        "verified_mser_words": len(mser_words),
        "merged_words": len(merged),
        "rules": {
            "page_min_confidence": PAGE_MIN_CONFIDENCE,
            "min_pass_support_same_text": MIN_PASS_SUPPORT,
            "text_agreement": "case-insensitive, diacritics ignored; among spellings given by >= 2 passes, the one with most diacritics is shown",
            "cluster_iou": CLUSTER_IOU,
            "mser_ocr": "eng, PSM 8, confidence >= 60, >= 3 alphanumeric characters",
            "merge_iou_below": MERGE_IOU,
            "merge_max_fraction_inside_kept_word": MERGE_MAX_INSIDE,
        },
    }
    return merged, diagnostics
