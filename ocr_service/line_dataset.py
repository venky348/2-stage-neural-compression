from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ocr_service.preprocess import binarize_document, find_line_boxes, normalize_document_background
from ocr_service.sequence_utils import (
    LineAnnotation,
    SEQUENCE_CHARSET,
    SEQUENCE_INPUT_WIDTH,
    build_vocabulary,
    prepare_line_image,
    sanitize_text,
)

try:
    import pytesseract
    from pytesseract import Output
except ImportError:  # pragma: no cover
    pytesseract = None
    Output = None


def group_line_annotations(image: np.ndarray) -> list[LineAnnotation]:
    if pytesseract is None or Output is None:
        raise RuntimeError("pytesseract is required to build line annotations.")

    data = pytesseract.image_to_data(image, config="--psm 6", output_type=Output.DICT)
    groups: dict[tuple[int, int, int], dict[str, object]] = {}

    for idx, text in enumerate(data["text"]):
        text = sanitize_text(str(text))
        if not text:
            continue
        key = (int(data["block_num"][idx]), int(data["par_num"][idx]), int(data["line_num"][idx]))
        left = int(data["left"][idx])
        top = int(data["top"][idx])
        width = int(data["width"][idx])
        height = int(data["height"][idx])
        if key not in groups:
            groups[key] = {
                "words": [],
                "confidences": [],
                "left": left,
                "top": top,
                "right": left + width,
                "bottom": top + height,
            }
        groups[key]["words"].append(text)
        try:
            conf = float(data["conf"][idx])
        except (ValueError, TypeError):
            conf = -1.0
        if conf >= 0:
            groups[key]["confidences"].append(conf)
        groups[key]["left"] = min(int(groups[key]["left"]), left)
        groups[key]["top"] = min(int(groups[key]["top"]), top)
        groups[key]["right"] = max(int(groups[key]["right"]), left + width)
        groups[key]["bottom"] = max(int(groups[key]["bottom"]), top + height)

    annotations: list[LineAnnotation] = []
    for key in sorted(groups):
        group = groups[key]
        text = sanitize_text(" ".join(group["words"]), charset=SEQUENCE_CHARSET)
        confidences = group["confidences"]
        avg_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0
        alpha_chars = sum(char.isalpha() for char in text)
        alpha_ratio = alpha_chars / max(1, len(text))
        if len(text) < 4 or avg_conf < 75.0 or alpha_ratio < 0.45:
            continue
        left = max(0, int(group["left"]) - 2)
        top = max(0, int(group["top"]) - 2)
        right = int(group["right"]) + 2
        bottom = int(group["bottom"]) + 2
        annotations.append(LineAnnotation(text=text, bbox=(left, top, right - left, bottom - top), confidence=avg_conf))
    return annotations


def build_projection_line_annotations(image: np.ndarray) -> list[LineAnnotation]:
    binary = binarize_document(image)
    projection_boxes = find_line_boxes(binary)
    tesseract_lines = group_line_annotations(image)
    if not projection_boxes or not tesseract_lines:
        return []

    matched: list[LineAnnotation] = []
    available = list(tesseract_lines)
    for box in projection_boxes:
        if not available:
            break
        x, y, w, h = box
        center_y = y + (h / 2.0)
        best_idx = min(
            range(len(available)),
            key=lambda idx: abs((available[idx].bbox[1] + available[idx].bbox[3] / 2.0) - center_y),
        )
        text = available.pop(best_idx).text
        matched.append(LineAnnotation(text=text, bbox=box))
    return matched


class NoisyLineOCRDataset(Dataset):
    def __init__(self, noisy_dir: str, clean_dir: str, cache_path: str | None = "reports/line_annotations_cache_v2.json", max_pages: int | None = None):
        self.noisy_dir = Path(noisy_dir)
        self.clean_dir = Path(clean_dir)
        self.cache_path = Path(cache_path) if cache_path else None
        self.char_to_index, _ = build_vocabulary()
        self.samples: list[tuple[Path, tuple[int, int, int, int], str]] = []
        cached_annotations = self._load_or_build_annotations()

        noisy_paths = sorted(self.noisy_dir.glob("*.png"))
        if max_pages is not None:
            noisy_paths = noisy_paths[:max_pages]

        for noisy_path in noisy_paths:
            clean_key = noisy_path.name.split("_")
            clean_name = f"{clean_key[0]}_Clean_{clean_key[-1]}"
            annotations = cached_annotations.get(clean_name)
            if not annotations:
                continue
            clean_path = self.clean_dir / clean_name
            for annotation in annotations:
                self.samples.append((noisy_path, tuple(annotation["bbox"]), annotation["text"]))
                if clean_path.exists():
                    self.samples.append((clean_path, tuple(annotation["bbox"]), annotation["text"]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        image_path, bbox, text = self.samples[idx]
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        image = normalize_document_background(image)
        x, y, w, h = bbox
        crop = image[y : y + h, x : x + w]
        prepared = self._augment_line(crop)
        target = torch.tensor([self.char_to_index[char] for char in text if char in self.char_to_index], dtype=torch.long)
        tensor = torch.tensor(prepared, dtype=torch.float32).unsqueeze(0)
        return tensor, target, text

    def _load_or_build_annotations(self) -> dict[str, list[dict[str, object]]]:
        if self.cache_path and self.cache_path.exists():
            return json.loads(self.cache_path.read_text(encoding="utf-8"))

        annotations: dict[str, list[dict[str, object]]] = {}
        for clean_path in sorted(self.clean_dir.glob("*.png")):
            clean_image = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
            clean_image = normalize_document_background(clean_image)
            annotations[clean_path.name] = [
                {"text": annotation.text, "bbox": list(annotation.bbox)}
                for annotation in build_projection_line_annotations(clean_image)
            ]

        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(annotations), encoding="utf-8")

        return annotations

    def _augment_line(self, crop: np.ndarray) -> np.ndarray:
        line = crop.copy()
        if np.random.rand() < 0.6:
            line = cv2.GaussianBlur(line, (3, 3), 0)
        if np.random.rand() < 0.7:
            noise = np.random.normal(0, np.random.uniform(2.0, 8.0), line.shape)
            line = np.clip(line + noise, 0, 255).astype(np.uint8)
        if np.random.rand() < 0.25:
            line = cv2.erode(line, np.ones((2, 2), np.uint8), iterations=1)
        return prepare_line_image(line)


def collate_line_batch(batch):
    images, targets, texts = zip(*batch)
    image_batch = torch.stack(images)
    target_lengths = torch.tensor([len(target) for target in targets], dtype=torch.long)
    flat_targets = torch.cat(targets) if targets else torch.tensor([], dtype=torch.long)
    input_lengths = torch.full((len(images),), SEQUENCE_INPUT_WIDTH // 4, dtype=torch.long)
    return image_batch, flat_targets, input_lengths, target_lengths, list(texts)
