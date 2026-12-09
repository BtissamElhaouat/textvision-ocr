"""Run the OCR pipeline over every image in a folder."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import sys

from .pipeline import run
from .recognizer import configure_tesseract

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def natural_key(path: Path):
    return [int(part) if part.isdigit() else part.casefold()
            for part in re.split(r"(\d+)", path.name)]


def _psm_value(value):
    if value == "auto":
        return value
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("PSM attendu : entier ou auto") from exc


def _run_job(job):
    image_path, out, mode, lang, min_area, max_area, psm, detector, recognition, ocr_mode, cmd = job
    try:
        configure_tesseract(cmd)
        result = run(image_path, out, mode, lang, min_area, max_area, psm, detector,
                     recognition, ocr_mode)
        return mode, result["count"], None
    except (ValueError, RuntimeError, OSError) as exc:
        return mode, None, str(exc)


def main():
    parser = argparse.ArgumentParser(description="Traiter toutes les images d’un dossier")
    parser.add_argument("--images", required=True, help="Dossier contenant les images")
    parser.add_argument("--out", default="outputs/batch")
    parser.add_argument("--preprocess", choices=["none", "adaptive", "both"], default="both")
    parser.add_argument("--detector", choices=["mser_baseline", "mser_grouped", "connected_components", "tesseract_page", "auto", "hybrid", "learned"], default="mser_baseline")
    parser.add_argument("--lang", default="eng")
    parser.add_argument("--ocr-mode", choices=["legacy", "enhanced"], default="legacy")
    parser.add_argument("--tesseract-cmd")
    parser.add_argument("--min-area", type=int, default=60)
    parser.add_argument("--max-area", type=int, default=12000)
    parser.add_argument("--psm", type=_psm_value, default=7, help="6, 7, 8, 11 ou auto")
    parser.add_argument("--workers", type=int, default=1, help="Processus parallèles (CPU)")
    parser.add_argument("--max-images", type=int, help="Échantillon déterministe réparti uniformément sur le dossier")
    parser.add_argument("--id-list", help="Fichier texte contenant les stems d’images à traiter, un par ligne")
    parser.add_argument("--detection-only", action="store_true", help="N’exécute pas Tesseract (utile pour régler les boîtes)")
    args = parser.parse_args()
    folder = Path(args.images)
    if not folder.is_dir():
        parser.error(f"Dossier introuvable : {folder}")
    paths = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS), key=natural_key)
    if not paths:
        parser.error(f"Aucune image trouvée dans {folder}")
    if args.id_list:
        if args.max_images is not None:
            parser.error("Utiliser --id-list ou --max-images, pas les deux")
        id_path=Path(args.id_list)
        if not id_path.is_file(): parser.error(f"Liste d’identifiants introuvable : {id_path}")
        requested={line.strip() for line in id_path.read_text(encoding="utf-8-sig").splitlines() if line.strip() and not line.lstrip().startswith("#")}
        available={p.stem:p for p in paths}
        missing=requested-set(available)
        if missing: parser.error(f"Images manquantes pour {len(missing)} identifiant(s), ex. {sorted(missing)[:5]}")
        paths=[p for p in paths if p.stem in requested]
        if not paths: parser.error("La liste d’identifiants est vide")
    if args.max_images is not None:
        if args.max_images < 1:
            parser.error("--max-images doit être supérieur à zéro")
        if args.max_images < len(paths):
            if args.max_images == 1:
                paths = [paths[len(paths)//2]]
            else:
                indices = [round(i * (len(paths)-1) / (args.max_images-1)) for i in range(args.max_images)]
                paths = [paths[index] for index in indices]
            print(f"Échantillon déterministe : {len(paths)} image(s), réparties dans le dossier source.")
    modes = ["none", "adaptive"] if args.preprocess == "both" else [args.preprocess]
    try:
        configure_tesseract(args.tesseract_cmd)
    except (RuntimeError, OSError) as exc:
        print(f"Erreur Tesseract : {exc}", file=sys.stderr)
        return 2
    successes = failures = 0
    jobs = [(image_path, args.out, mode, args.lang, args.min_area, args.max_area,
             args.psm, args.detector, not args.detection_only, args.ocr_mode,
             args.tesseract_cmd)
            for image_path in paths for mode in modes]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            outcomes = list(pool.map(_run_job, jobs))
    else:
        outcomes = [_run_job(job) for job in jobs]
    for (image_path, *_rest), (mode, count, error) in zip(jobs, outcomes):
        if error is None:
            successes += 1
            print(f"OK {image_path.name} [{mode}] : {count} zones")
        else:
            failures += 1
            print(f"ÉCHEC {image_path.name} [{mode}] : {error}", file=sys.stderr)
    print(f"Terminé : {successes} exécution(s) réussie(s), {failures} échec(s), {len(paths)} image(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
