"""Evaluate saved pipeline JSON against simple JSON or ICDAR polygon ground truth."""
import argparse
import json
import re
from pathlib import Path


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    inter = max(0, min(ax+aw, bx+bw)-max(ax,bx)) * max(0, min(ay+ah, by+bh)-max(ay,by))
    union = aw*ah + bw*bh - inter
    return inter / union if union else 0.0


def edit_distance(a, b):
    prev = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1]+1, prev[j]+1, prev[j-1]+(ca != cb)))
        prev = cur
    return prev[-1]


def normalize(s):
    return re.sub(r"\s+", " ", s.strip().casefold())


def load_gt_details(path):
    """Return (scored annotations, ICDAR don't-care rectangles)."""
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        rows, ignored = [], []
        for a in data["annotations"]:
            row = (tuple(map(float, a["bbox"])), str(a.get("text", "")))
            (ignored if row[1].strip() == "###" else rows).append(row[0] if row[1].strip() == "###" else row)
        return rows, ignored
    # ICDAR word polygon format: x1,y1,...,x4,y4,text; last field may contain commas.
    rows, ignored = [], []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split(",", 8)
        if len(parts) < 9: continue
        try: coords = list(map(float, parts[:8]))
        except ValueError: continue
        xs, ys = coords[0::2], coords[1::2]
        text = parts[8].strip().strip('"')
        bbox = (min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys))
        # Keep don't-care boxes so predictions in those regions are not FP.
        (ignored if text == "###" else rows).append(bbox if text == "###" else (bbox, text))
    return rows, ignored


def load_gt(path):
    """Compatibility helper returning only scored ground-truth regions."""
    return load_gt_details(path)[0]


def _overlap_fraction_of_prediction(ignore_box, prediction_box):
    x, y, w, h = prediction_box
    ix, iy, iw, ih = ignore_box
    intersection = max(0, min(x+w, ix+iw)-max(x,ix)) * max(0, min(y+h, iy+ih)-max(y,iy))
    return intersection / max(1, w*h)


def evaluate_pair(gt_boxes, predictions, threshold=.5, ignored_regions=None):
    ignored_regions = ignored_regions or []
    pairs = sorted(((iou(g[0], p["bbox"]), gi, pi) for gi, g in enumerate(gt_boxes)
                    for pi, p in enumerate(predictions)), reverse=True)
    used_g, used_p, matches = set(), set(), []
    for score, gi, pi in pairs:
        if score < threshold: break
        if gi not in used_g and pi not in used_p:
            used_g.add(gi); used_p.add(pi); matches.append((gi, pi, score))
    tp = len(matches); fn = len(gt_boxes)-tp
    matched_predictions = {pi for _, pi, _ in matches}
    ignored_predictions = {
        pi for pi, prediction in enumerate(predictions) if pi not in matched_predictions
        and any(_overlap_fraction_of_prediction(region, prediction["bbox"]) >= .5
                for region in ignored_regions)
    }
    false_positive_indices = set(range(len(predictions))) - matched_predictions - ignored_predictions
    fp = len(false_positive_indices)
    precision = tp/(tp+fp) if tp+fp else (1.0 if not gt_boxes else 0.0)
    recall = tp/(tp+fn) if tp+fn else 1.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    # Include each reference: undetected words have empty hypothesis (full deletion cost).
    refs, hyps, matched_refs, matched_hyps = [], [], [], []
    match_map = {gi: pi for gi, pi, _ in matches}
    for gi, (bbox, text) in enumerate(gt_boxes):
        reference = normalize(text)
        hypothesis = normalize(predictions[match_map[gi]]["text"]) if gi in match_map else ""
        refs.append(reference); hyps.append(hypothesis)
        if gi in match_map:
            matched_refs.append(reference); matched_hyps.append(hypothesis)
    ref_chars = sum(len(s) for s in refs); char_errors = sum(edit_distance(a,b) for a,b in zip(refs,hyps))
    ref_words = sum(len(s.split()) for s in refs); word_errors = sum(edit_distance(a.split(),b.split()) for a,b in zip(refs,hyps))
    matched_ref_chars=sum(map(len,matched_refs))
    matched_char_errors=sum(edit_distance(a,b) for a,b in zip(matched_refs,matched_hyps))
    matched_ref_words=sum(len(s.split()) for s in matched_refs)
    matched_word_errors=sum(edit_distance(a.split(),b.split()) for a,b in zip(matched_refs,matched_hyps))
    return {"gt":len(gt_boxes), "predictions":len(predictions)-len(ignored_predictions), "tp":tp, "fp":fp, "fn":fn,
            "precision":precision, "recall":recall, "f1":f1,
            "char_errors":char_errors, "reference_characters":ref_chars,
            "cer":char_errors/ref_chars if ref_chars else None,
            "word_errors":word_errors, "reference_words":ref_words,
            "wer":word_errors/ref_words if ref_words else None,
            "matched_char_errors":matched_char_errors,
            "matched_reference_characters":matched_ref_chars,
            "cer_matched":matched_char_errors/matched_ref_chars if matched_ref_chars else None,
            "matched_word_errors":matched_word_errors,
            "matched_reference_words":matched_ref_words,
            "wer_matched":matched_word_errors/matched_ref_words if matched_ref_words else None,
            "char_errors_with_fp":char_errors + sum(len(normalize(predictions[i].get("text", ""))) for i in false_positive_indices),
            "cer_with_fp":(char_errors + sum(len(normalize(predictions[i].get("text", ""))) for i in false_positive_indices))/ref_chars if ref_chars else None,
            "word_errors_with_fp":word_errors + sum(len(normalize(predictions[i].get("text", "")).split()) for i in false_positive_indices),
            "wer_with_fp":(word_errors + sum(len(normalize(predictions[i].get("text", "")).split()) for i in false_positive_indices))/ref_words if ref_words else None,
            "ignored_predictions":len(ignored_predictions), "matched":tp}


def find_annotation(folder, stem):
    for candidate in (folder / f"{stem}.json", folder / f"gt_{stem}.txt", folder / f"{stem}.txt"):
        if candidate.exists(): return candidate
    return None


def main():
    p = argparse.ArgumentParser(description="Évaluer des résultats JSON sauvegardés contre les annotations")
    p.add_argument("--images", required=True, help="Dossier des images")
    p.add_argument("--ground-truth", required=True, help="Dossier JSON ou gt_*.txt")
    p.add_argument("--results", default="outputs", help="Dossier des *_results.json du pipeline")
    p.add_argument("--out", default="outputs/evaluation.json"); p.add_argument("--iou", type=float, default=.5)
    p.add_argument("--id-list", help="Évaluer uniquement les stems listés, un par ligne")
    a = p.parse_args(); images = Path(a.images); gt_dir = Path(a.ground_truth); results_dir = Path(a.results)
    rows=[]; pipeline_configs=[]
    image_paths=sorted(p for p in images.iterdir() if p.is_file())
    if a.id_list:
        list_path=Path(a.id_list)
        if not list_path.is_file(): p.error(f"Liste d’identifiants introuvable : {list_path}")
        requested={line.strip() for line in list_path.read_text(encoding="utf-8-sig").splitlines() if line.strip() and not line.lstrip().startswith("#")}
        available={path.stem:path for path in image_paths}
        missing=requested-set(available)
        if missing: p.error(f"Images absentes du dossier : {sorted(missing)[:5]}")
        image_paths=[available[stem] for stem in sorted(requested)]
    for image in image_paths:
        if not image.is_file(): continue
        gt_path = find_annotation(gt_dir, image.stem)
        if not gt_path: continue
        gt, ignored_gt = load_gt_details(gt_path)
        for result_path in sorted(results_dir.glob(f"{image.stem}_*_results.json")):
            payload=json.loads(result_path.read_text(encoding="utf-8"));
            config={key:payload.get(key) for key in ("detector","preprocessing","ocr","ocr_mode","recognition_enabled","language","psm","mser_min_area","mser_max_area","tesseract_page_filters")}
            if config not in pipeline_configs: pipeline_configs.append(config)
            metrics=evaluate_pair(gt, payload.get("detections", []), a.iou, ignored_regions=ignored_gt)
            recognition_enabled=payload.get("recognition_enabled",True)
            if not recognition_enabled:
                metrics.update({"char_errors":None,"reference_characters":None,"cer":None,
                                "word_errors":None,"reference_words":None,"wer":None,
                                "matched_char_errors":None,"matched_reference_characters":None,"cer_matched":None,
                                "matched_word_errors":None,"matched_reference_words":None,"wer_matched":None,
                                "char_errors_with_fp":None,"cer_with_fp":None,
                                "word_errors_with_fp":None,"wer_with_fp":None})
            rows.append({"image":image.name,"configuration":payload.get("preprocessing"),
                         "detector":payload.get("detector"),"ocr_mode":payload.get("ocr_mode"),
                         "language":payload.get("language"),"psm":payload.get("psm"),
                         "recognition_evaluated":recognition_enabled,**metrics})
    if not rows:
        p.error("Aucun couple image/annotation/résultat trouvé. Exécuter d’abord le pipeline et vérifier les noms de base.")
    # Aggregate separately by preprocessing. Detection metrics are micro scores
    # from total TP/FP/FN; CER/WER are weighted by total reference characters/words.
    summaries={}
    for config in sorted({str(r["configuration"]) for r in rows}):
        subset=[r for r in rows if str(r["configuration"]) == config]
        tp=sum(r["tp"] for r in subset); fp=sum(r["fp"] for r in subset); fn=sum(r["fn"] for r in subset)
        precision=tp/(tp+fp) if tp+fp else 0.0
        recall=tp/(tp+fn) if tp+fn else None
        f1=2*precision*recall/(precision+recall) if recall is not None and precision+recall else 0.0
        ocr_subset=[r for r in subset if r["recognition_evaluated"]]
        chars=sum(r["reference_characters"] for r in ocr_subset); words=sum(r["reference_words"] for r in ocr_subset)
        summaries[config]={"images":len(subset),"ground_truth_regions":sum(r["gt"] for r in subset),
            "predictions":sum(r["predictions"] for r in subset),"tp":tp,"fp":fp,"fn":fn,
            "ignored_predictions":sum(r.get("ignored_predictions",0) for r in subset),
            "precision_micro":precision,"recall_micro":recall,"f1_micro":f1,
            "ocr_images":len(ocr_subset),
            "character_errors":sum(r["char_errors"] for r in ocr_subset) if ocr_subset else None,
            "reference_characters":chars if ocr_subset else None,
            "cer_micro":sum(r["char_errors"] for r in ocr_subset)/chars if chars else None,
            "word_errors":sum(r["word_errors"] for r in ocr_subset) if ocr_subset else None,
            "reference_words":words if ocr_subset else None,
            "wer_micro":sum(r["word_errors"] for r in ocr_subset)/words if words else None,
            "matched_character_errors":sum(r["matched_char_errors"] for r in ocr_subset) if ocr_subset else None,
            "matched_reference_characters":sum(r["matched_reference_characters"] for r in ocr_subset) if ocr_subset else None,
            "cer_matched_micro":sum(r["matched_char_errors"] for r in ocr_subset)/sum(r["matched_reference_characters"] for r in ocr_subset) if ocr_subset and sum(r["matched_reference_characters"] for r in ocr_subset) else None,
            "matched_word_errors":sum(r["matched_word_errors"] for r in ocr_subset) if ocr_subset else None,
            "matched_reference_words":sum(r["matched_reference_words"] for r in ocr_subset) if ocr_subset else None,
            "wer_matched_micro":sum(r["matched_word_errors"] for r in ocr_subset)/sum(r["matched_reference_words"] for r in ocr_subset) if ocr_subset and sum(r["matched_reference_words"] for r in ocr_subset) else None,
            "character_errors_with_fp":sum(r["char_errors_with_fp"] for r in ocr_subset) if ocr_subset else None,
            "cer_with_fp_micro":sum(r["char_errors_with_fp"] for r in ocr_subset)/chars if chars else None,
            "word_errors_with_fp":sum(r["word_errors_with_fp"] for r in ocr_subset) if ocr_subset else None,
            "wer_with_fp_micro":sum(r["word_errors_with_fp"] for r in ocr_subset)/words if words else None}
    output={"iou_threshold":a.iou,"matching":"greedy one-to-one, candidate pairs sorted by IoU descending",
            "polygon_handling":"ICDAR quadrilaterals converted to axis-aligned bounding rectangles",
            "ignored_transcriptions":["###"],
            "ignore_handling":"After true matching, an unmatched prediction with at least 50% of its area inside an ICDAR ### rectangle is excluded from FP and OCR text errors; ignore polygons are axis-aligned rectangles locally.",
            "cer_wer_protocol":"cer/wer include missed GT deletions and matched-region edit errors but exclude unmatched false-positive text; cer_with_fp/wer_with_fp add unmatched prediction text as insertions. matched cer/wer include only correctly matched regions.",
            "pipeline_configurations":pipeline_configs,
            "summary_by_preprocessing":summaries,"images":rows}
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
