from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


MODEL_INPUT_SIZE = (128, 32)
CHAR_INPUT_SIZE = 48


@dataclass
class SegmentedCharacter:
    image: np.ndarray
    bbox: tuple[int, int, int, int]


def decode_image(image_bytes: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Unable to decode uploaded image.")
    return image


def resize_for_denoiser(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, MODEL_INPUT_SIZE, interpolation=cv2.INTER_AREA)


def normalize(image: np.ndarray) -> np.ndarray:
    return image.astype(np.float32) / 255.0


def prepare_denoiser_input(image: np.ndarray) -> np.ndarray:
    resized = resize_for_denoiser(image)
    return normalize(resized)[None, None, :, :]


def postprocess_denoised_image(image: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    restored = cv2.resize(image, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_CUBIC)
    restored = np.clip(restored * 255.0, 0, 255).astype(np.uint8)
    restored = cv2.fastNlMeansDenoising(restored, None, h=12, templateWindowSize=7, searchWindowSize=21)
    return restored


def binarize_document(image: np.ndarray) -> np.ndarray:
    filtered = cv2.GaussianBlur(image, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        filtered,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        15,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


def normalize_document_background(image: np.ndarray, blur_sigma: float = 21.0) -> np.ndarray:
    background = cv2.GaussianBlur(image, (0, 0), blur_sigma)
    normalized = cv2.divide(image, background, scale=255)
    return np.clip(normalized, 0, 255).astype(np.uint8)


def find_line_boxes(binary: np.ndarray) -> list[tuple[int, int, int, int]]:
    horizontal = (binary > 0).sum(axis=1)
    threshold = max(10, int(horizontal.max() * 0.08))
    boxes: list[tuple[int, int, int, int]] = []
    start = None

    for idx, value in enumerate(horizontal):
        if value >= threshold and start is None:
            start = idx
        elif value < threshold and start is not None:
            if idx - start >= 12:
                rows = binary[start:idx, :]
                cols = np.where(rows.sum(axis=0) > 0)[0]
                if cols.size:
                    boxes.append((int(cols[0]), start, int(cols[-1] - cols[0] + 1), idx - start))
            start = None

    if start is not None:
        rows = binary[start:, :]
        cols = np.where(rows.sum(axis=0) > 0)[0]
        if cols.size:
            boxes.append((int(cols[0]), start, int(cols[-1] - cols[0] + 1), binary.shape[0] - start))

    return boxes


def segment_line_characters(line_binary: np.ndarray) -> list[SegmentedCharacter]:
    contours, _ = cv2.findContours(line_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 3 or h < 8:
            continue
        boxes.append((x, y, w, h))

    boxes.sort(key=lambda box: box[0])
    characters: list[SegmentedCharacter] = []

    for x, y, w, h in boxes:
        patch = line_binary[y : y + h, x : x + w]
        characters.append(
            SegmentedCharacter(
                image=pad_character(patch),
                bbox=(x, y, w, h),
            )
        )

    return characters


def pad_character(image: np.ndarray, size: int = CHAR_INPUT_SIZE) -> np.ndarray:
    h, w = image.shape
    scale = min((size - 8) / max(h, 1), (size - 8) / max(w, 1))
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), dtype=np.uint8)
    y_offset = (size - resized.shape[0]) // 2
    x_offset = (size - resized.shape[1]) // 2
    canvas[y_offset : y_offset + resized.shape[0], x_offset : x_offset + resized.shape[1]] = resized
    return canvas
