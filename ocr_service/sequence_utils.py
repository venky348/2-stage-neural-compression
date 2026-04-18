from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch


SEQUENCE_CHARSET = " " + "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:!?'-()/"
BLANK_INDEX = 0
SEQUENCE_INPUT_HEIGHT = 16
SEQUENCE_INPUT_WIDTH = 512


@dataclass
class LineAnnotation:
    text: str
    bbox: tuple[int, int, int, int]
    confidence: float = 0.0


def sanitize_text(text: str, charset: str = SEQUENCE_CHARSET) -> str:
    allowed = set(charset)
    text = text.replace("\n", " ").replace("\r", " ")
    text = "".join(char for char in text if char in allowed)
    return " ".join(text.split()).strip()


def build_vocabulary(charset: str = SEQUENCE_CHARSET) -> tuple[dict[str, int], dict[int, str]]:
    char_to_index = {char: idx + 1 for idx, char in enumerate(charset)}
    index_to_char = {idx + 1: char for idx, char in enumerate(charset)}
    return char_to_index, index_to_char


def prepare_line_image(image: np.ndarray, target_width: int = SEQUENCE_INPUT_WIDTH, target_height: int = SEQUENCE_INPUT_HEIGHT) -> np.ndarray:
    if image.ndim != 2:
        raise ValueError("Line image must be grayscale.")

    h, w = image.shape
    if h == 0 or w == 0:
        return np.zeros((target_height, target_width), dtype=np.float32)

    scale = target_height / h
    resized_width = max(1, min(target_width, int(round(w * scale))))
    resized = cv2.resize(image, (resized_width, target_height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_height, target_width), dtype=np.uint8)
    canvas[:, :resized_width] = resized
    return canvas.astype(np.float32) / 255.0


def greedy_ctc_decode(logits: torch.Tensor, index_to_char: dict[int, str]) -> str:
    # logits: (batch, time, classes)
    predictions = torch.argmax(logits, dim=2)
    outputs: list[str] = []

    for sequence in predictions:
        prev = BLANK_INDEX
        chars: list[str] = []
        for token in sequence.tolist():
            if token != BLANK_INDEX and token != prev:
                char = index_to_char.get(token)
                if char is not None:
                    chars.append(char)
            prev = token
        outputs.append("".join(chars).strip())

    return outputs[0] if len(outputs) == 1 else "\n".join(outputs)
