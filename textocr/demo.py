"""Create a synthetic image for checking the CLI; not benchmark data."""
import argparse
from pathlib import Path
import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", default="data/demo")
    out = Path(p.parse_args().out); out.mkdir(parents=True, exist_ok=True)
    img = np.full((320, 800, 3), 238, np.uint8)
    cv2.rectangle(img, (60, 65), (740, 250), (35, 52, 68), -1)
    cv2.putText(img, "HELLO TEXT", (90, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / "demo_sign.png"), img)
    (out / "NOTICE.txt").write_text("Image synthétique générée par textocr.demo ; démo logicielle, pas un jeu de données ni une évaluation.", encoding="utf-8")
    print(out / "demo_sign.png")

if __name__ == "__main__": main()
