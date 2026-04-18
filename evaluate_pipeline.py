from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import pytesseract

from compression_service.huffman import compress_text, decompress_bits
from compression_service.utils import pack_bits, unpack_bits
from ocr_service.utils import get_device, load_classifier, load_denoiser, run_ocr
from shared.metrics import character_accuracy, character_error_rate, normalize_ocr_text


SIMULATED_NOISY_DIR = Path("data/Hackathon Case 2 Data/SimulatedNoisyOffice/simulated_noisy_images_grayscale")
SIMULATED_CLEAN_DIR = Path("data/Hackathon Case 2 Data/SimulatedNoisyOffice/clean_images_grayscale")
REAL_NOISY_DIR = Path("data/Hackathon Case 2 Data/RealNoisyOffice/real_noisy_images_grayscale")
DEFAULT_REFERENCE_FILE = Path("reports/reference_text_bootstrap.json")
DEFAULT_REPORT_DIR = Path("reports")


def parse_filename(path: Path) -> dict[str, str]:
    prefix, noise, split = path.stem.split("_")
    return {"prefix": prefix, "noise": noise, "split": split}


def clean_name_for(noisy_path: Path) -> str:
    info = parse_filename(noisy_path)
    return f"{info['prefix']}_Clean_{info['split']}.png"


def load_references(reference_file: Path | None) -> tuple[dict[str, str], str]:
    if reference_file and reference_file.exists():
        data = json.loads(reference_file.read_text(encoding="utf-8"))
        return {name: normalize_ocr_text(value["text"] if isinstance(value, dict) else value) for name, value in data.items()}, "reference-file"
    return {}, "clean-image-tesseract"


def extract_reference_from_clean(clean_image_path: Path) -> str:
    image = cv2.imread(str(clean_image_path), cv2.IMREAD_GRAYSCALE)
    text = pytesseract.image_to_string(image, config="--psm 6")
    return normalize_ocr_text(text)


def compress_roundtrip(text: str) -> dict[str, float | int | bool]:
    result = compress_text(text)
    payload, padding = pack_bits(result["bitstring"])
    restored = decompress_bits(unpack_bits(payload, padding))
    compressed_bits = len(result["bitstring"])
    original_bits = len(text.encode("utf-8")) * 8
    return {
        "compressed_bits": compressed_bits,
        "original_bits": original_bits,
        "compression_ratio": (compressed_bits / original_bits) if original_bits else 0.0,
        "lossless": restored == text,
        "symbol_count": result["symbol_count"],
    }


def evaluate_simulated_dataset(
    decoder: str,
    split_filter: str | None,
    reference_file: Path | None,
) -> dict:
    device = get_device()
    denoiser = load_denoiser(device)
    classifier = load_classifier(device)
    reference_map, reference_mode = load_references(reference_file)

    records: list[dict] = []
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for noisy_path in sorted(SIMULATED_NOISY_DIR.glob("*.png")):
        info = parse_filename(noisy_path)
        if split_filter and info["split"] != split_filter:
            continue

        clean_name = clean_name_for(noisy_path)
        clean_path = SIMULATED_CLEAN_DIR / clean_name
        reference_text = reference_map.get(clean_name) or extract_reference_from_clean(clean_path)

        start = time.perf_counter()
        ocr_result = run_ocr(noisy_path.read_bytes(), denoiser, classifier, device, decoder=decoder)
        ocr_latency_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        compression = compress_roundtrip(ocr_result["text"])
        compression_latency_ms = (time.perf_counter() - start) * 1000.0

        record = {
            "file": noisy_path.name,
            "clean_file": clean_name,
            "split": info["split"],
            "noise": info["noise"],
            "reference_text": reference_text,
            "ocr_text": normalize_ocr_text(ocr_result["text"]),
            "backend_used": ocr_result["backend_used"],
            "cer": character_error_rate(reference_text, ocr_result["text"]),
            "character_accuracy": character_accuracy(reference_text, ocr_result["text"]),
            "ocr_latency_ms": ocr_latency_ms,
            "compression_latency_ms": compression_latency_ms,
            "compression_ratio": compression["compression_ratio"],
            "lossless": compression["lossless"],
            "lines_detected": ocr_result["lines_detected"],
            "characters_detected": ocr_result["characters_detected"],
        }
        records.append(record)
        grouped[(info["split"], info["noise"])].append(record)

    summaries = []
    for (split, noise), items in sorted(grouped.items()):
        summaries.append(
            {
                "split": split,
                "noise": noise,
                "count": len(items),
                "mean_cer": mean(item["cer"] for item in items),
                "mean_character_accuracy": mean(item["character_accuracy"] for item in items),
                "mean_ocr_latency_ms": mean(item["ocr_latency_ms"] for item in items),
                "mean_compression_latency_ms": mean(item["compression_latency_ms"] for item in items),
                "mean_compression_ratio": mean(item["compression_ratio"] for item in items),
                "lossless_rate": mean(1.0 if item["lossless"] else 0.0 for item in items),
            }
        )

    split_summaries = []
    for split in sorted({record["split"] for record in records}):
        items = [record for record in records if record["split"] == split]
        split_summaries.append(
            {
                "split": split,
                "count": len(items),
                "mean_cer": mean(item["cer"] for item in items),
                "mean_character_accuracy": mean(item["character_accuracy"] for item in items),
                "mean_ocr_latency_ms": mean(item["ocr_latency_ms"] for item in items),
                "mean_compression_latency_ms": mean(item["compression_latency_ms"] for item in items),
                "mean_compression_ratio": mean(item["compression_ratio"] for item in items),
                "lossless_rate": mean(1.0 if item["lossless"] else 0.0 for item in items),
            }
        )

    validation_summary = next((summary for summary in split_summaries if summary["split"] == "VA"), None)
    eligibility = "unverifiable-with-pseudo-ground-truth"
    if reference_mode == "reference-file" and validation_summary is not None:
        eligibility = "eligible" if validation_summary["mean_character_accuracy"] >= 0.95 and validation_summary["lossless_rate"] == 1.0 else "not-yet-eligible"

    return {
        "reference_mode": reference_mode,
        "decoder": decoder,
        "records": records,
        "summary_by_split": split_summaries,
        "summary_by_split_and_noise": summaries,
        "validation_scoring_status": eligibility,
    }


def evaluate_real_dataset(decoder: str) -> dict:
    if not REAL_NOISY_DIR.exists():
        return {"available": False, "records": []}

    device = get_device()
    denoiser = load_denoiser(device)
    classifier = load_classifier(device)
    records = []

    for image_path in sorted(REAL_NOISY_DIR.glob("*.png")):
        start = time.perf_counter()
        ocr_result = run_ocr(image_path.read_bytes(), denoiser, classifier, device, decoder=decoder)
        latency_ms = (time.perf_counter() - start) * 1000.0
        compression = compress_roundtrip(ocr_result["text"])
        records.append(
            {
                "file": image_path.name,
                "ocr_text": normalize_ocr_text(ocr_result["text"]),
                "backend_used": ocr_result["backend_used"],
                "ocr_latency_ms": latency_ms,
                "compression_ratio": compression["compression_ratio"],
                "lossless": compression["lossless"],
            }
        )

    return {"available": True, "records": records}


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def write_csv(records: list[dict], path: Path):
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def write_markdown_report(simulated: dict, real: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Pipeline Evaluation Report",
        "",
        f"- Decoder: `{simulated['decoder']}`",
        f"- Reference mode: `{simulated['reference_mode']}`",
        f"- Validation scoring status: `{simulated['validation_scoring_status']}`",
        "",
        "## Split Summary",
        "",
        "| Split | Count | Mean CER | Mean Char Accuracy | OCR Latency (ms) | Compression Latency (ms) | Compression Ratio | Lossless Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for summary in simulated["summary_by_split"]:
        lines.append(
            f"| {summary['split']} | {summary['count']} | {summary['mean_cer']:.4f} | {summary['mean_character_accuracy']:.4f} | "
            f"{summary['mean_ocr_latency_ms']:.2f} | {summary['mean_compression_latency_ms']:.2f} | "
            f"{summary['mean_compression_ratio']:.4f} | {summary['lossless_rate']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Split + Noise Summary",
            "",
            "| Split | Noise | Count | Mean CER | Mean Char Accuracy | Compression Ratio | Lossless Rate |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for summary in simulated["summary_by_split_and_noise"]:
        lines.append(
            f"| {summary['split']} | {summary['noise']} | {summary['count']} | {summary['mean_cer']:.4f} | "
            f"{summary['mean_character_accuracy']:.4f} | {summary['mean_compression_ratio']:.4f} | {summary['lossless_rate']:.4f} |"
        )

    lines.extend(["", "## Notes", ""])
    lines.append("- `reference-file` means metrics are computed against a saved transcript file.")
    lines.append("- `clean-image-tesseract` means metrics are approximate because clean-page OCR is being used as pseudo ground truth.")
    lines.append("- `lossless_rate` should be 1.0 for a valid Stage 2 submission.")

    if real["available"]:
        lines.extend(["", "## Real Dataset", "", f"- Evaluated {len(real['records'])} unlabeled real images for demo-only OCR output."])
    else:
        lines.extend(["", "## Real Dataset", "", "- RealNoisyOffice images were not present locally, so this section was skipped."])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the OCR + compression pipeline across the dataset.")
    parser.add_argument("--decoder", choices=["cnn", "tesseract", "hybrid"], default="hybrid")
    parser.add_argument("--split", choices=["TR", "VA", "TE"], default=None)
    parser.add_argument("--reference-file", type=Path, default=DEFAULT_REFERENCE_FILE)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()

    simulated = evaluate_simulated_dataset(args.decoder, args.split, args.reference_file)
    real = evaluate_real_dataset(args.decoder)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "simulated_evaluation.json").write_text(json.dumps(simulated, indent=2), encoding="utf-8")
    if real["records"]:
        (args.report_dir / "real_evaluation.json").write_text(json.dumps(real, indent=2), encoding="utf-8")
    write_csv(simulated["records"], args.report_dir / "simulated_evaluation.csv")
    if real["records"]:
        write_csv(real["records"], args.report_dir / "real_evaluation.csv")
    write_markdown_report(simulated, real, args.report_dir / "evaluation_report.md")

    print(f"wrote {(args.report_dir / 'evaluation_report.md')}")
    for summary in simulated["summary_by_split"]:
        print(
            f"{summary['split']}: count={summary['count']} cer={summary['mean_cer']:.4f} "
            f"char_acc={summary['mean_character_accuracy']:.4f} compression_ratio={summary['mean_compression_ratio']:.4f} "
            f"lossless_rate={summary['lossless_rate']:.4f}"
        )
    print(f"validation_scoring_status={simulated['validation_scoring_status']}")


if __name__ == "__main__":
    main()
