"""Print a Markdown table from the *_evaluation_local.json files of a folder."""
import json
import sys
from pathlib import Path

ORDER = ["mser_baseline", "mser_grouped", "connected_components", "tesseract_page", "auto", "hybrid", "learned"]


def pct(value):
    return "—" if value is None else f"{value * 100:.2f}".replace(".", ",")


def main(folder):
    folder = Path(folder)
    rows = []
    for name in ORDER:
        path = folder / f"{name}_evaluation_local.json"
        if not path.is_file():
            continue
        m = json.loads(path.read_text(encoding="utf-8"))["summary_by_preprocessing"]["none"]
        rows.append(f"| {name} | {m['images']} | {m['predictions']} | {m['tp']} / {m['fp']} / {m['fn']} | "
                    f"{pct(m['precision_micro'])} | {pct(m['recall_micro'])} | {pct(m['f1_micro'])} | "
                    f"{pct(m['cer_micro'])} / {pct(m['wer_micro'])} | "
                    f"{pct(m['cer_with_fp_micro'])} / {pct(m['wer_with_fp_micro'])} |")
    print("| Méthode | Images | Boîtes évaluées | TP / FP / FN | Précision % | Rappel % | F1 % | CER / WER % | CER / WER + FP % |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    print("\n".join(rows))
    print("\nÉvaluation locale (rectangles, IoU 0,5) : pas un score officiel ICDAR.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/v2_test100")
