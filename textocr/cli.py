import argparse
import sys


def main():
    p = argparse.ArgumentParser(description="Détection MSER et OCR Tesseract sur une image")
    p.add_argument("--image", required=True); p.add_argument("--out", default="outputs")
    p.add_argument("--preprocess", choices=["none", "adaptive", "both"], default="both")
    p.add_argument("--detector", choices=["mser_baseline", "mser_grouped", "connected_components", "tesseract_page"], default="mser_baseline")
    p.add_argument("--lang", default="eng"); p.add_argument("--tesseract-cmd")
    p.add_argument("--ocr-mode", choices=["legacy", "enhanced"], default="legacy")
    p.add_argument("--min-area", type=int, default=60); p.add_argument("--max-area", type=int, default=12000)
    p.add_argument("--psm", type=int, default=7)
    a = p.parse_args()
    try:
        # Delay optional runtime imports so --help works before installation.
        from .pipeline import run
        from .recognizer import configure_tesseract
        configure_tesseract(a.tesseract_cmd)
        modes = ["none", "adaptive"] if a.preprocess == "both" else [a.preprocess]
        for mode in modes:
            result = run(a.image, a.out, mode, a.lang, a.min_area, a.max_area,
                         a.psm, a.detector, ocr_mode=a.ocr_mode)
            print(f"{mode}: {result['count']} proposition(s); résultats dans {a.out}")
    except (ValueError, RuntimeError, OSError, ModuleNotFoundError) as exc:
        if isinstance(exc, ModuleNotFoundError):
            missing = exc.name or "module requis"
            exc = RuntimeError(f"Dépendance Python manquante ({missing}). Installez les dépendances avec : pip install -r requirements.txt")
        print(f"Erreur : {exc}", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
