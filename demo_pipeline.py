from __future__ import annotations

import argparse
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser(description="Run the full OCR -> compression -> decompression demo.")
    parser.add_argument("image", type=Path, help="Path to the noisy document image.")
    parser.add_argument("--ocr-url", default="http://127.0.0.1:8000/ocr")
    parser.add_argument("--compression-url", default="http://127.0.0.1:8001")
    parser.add_argument("--decoder", choices=["cnn", "tesseract", "hybrid"], default="hybrid")
    args = parser.parse_args()

    with args.image.open("rb") as handle:
        response = requests.post(
            args.ocr_url,
            params={"decoder": args.decoder},
            files={"file": (args.image.name, handle, "image/png")},
            timeout=120,
        )
    response.raise_for_status()
    ocr_payload = response.json()

    compression_response = requests.post(
        f"{args.compression_url}/compress",
        json={"text": ocr_payload["text"]},
        timeout=120,
    )
    compression_response.raise_for_status()
    compressed = compression_response.json()

    decompression_response = requests.post(
        f"{args.compression_url}/decompress",
        json={"encoded": compressed["encoded"], "padding": compressed["padding"]},
        timeout=120,
    )
    decompression_response.raise_for_status()
    restored = decompression_response.json()

    print("OCR text:")
    print(ocr_payload["text"])
    print()
    print("Compression metrics:")
    print(f"  compression_ratio={compressed['compression_ratio']:.4f}")
    print(f"  entropy={compressed['entropy']:.4f}")
    print(f"  encoding_efficiency={compressed['encoding_efficiency']:.4f}")
    print(f"  lossless={restored['text'] == ocr_payload['text']}")


if __name__ == "__main__":
    main()
