from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import pytesseract

from shared.metrics import normalize_ocr_text


DEFAULT_CLEAN_DIR = Path("data/Hackathon Case 2 Data/SimulatedNoisyOffice/clean_images_grayscale")
DEFAULT_OUTPUT = Path("reports/reference_text_bootstrap.json")


def extract_text(image_path: Path) -> str:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    text = pytesseract.image_to_string(image, config="--psm 6")
    return normalize_ocr_text(text)


def main():
    parser = argparse.ArgumentParser(description="Bootstrap reference transcripts from clean document images.")
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    references = {}
    for image_path in sorted(args.clean_dir.glob("*.png")):
        references[image_path.name] = {
            "text": extract_text(image_path),
            "source": "tesseract-clean-image",
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(references, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
