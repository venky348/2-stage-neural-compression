from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ocr_service.preprocess import SegmentedCharacter, find_line_boxes, segment_line_characters


@dataclass
class OCRLine:
    bbox: tuple[int, int, int, int]
    characters: list[SegmentedCharacter]


def segment_document(binary_image: np.ndarray) -> list[OCRLine]:
    lines: list[OCRLine] = []
    for x, y, w, h in find_line_boxes(binary_image):
        line_patch = binary_image[y : y + h, x : x + w]
        characters = segment_line_characters(line_patch)
        if characters:
            lines.append(OCRLine(bbox=(x, y, w, h), characters=characters))
    return lines


def estimate_spaces(characters: list[SegmentedCharacter]) -> list[bool]:
    if len(characters) < 2:
        return []

    widths = [char.bbox[2] for char in characters]
    median_width = max(1.0, float(np.median(widths)))
    spaces: list[bool] = []

    for current, nxt in zip(characters, characters[1:]):
        current_end = current.bbox[0] + current.bbox[2]
        gap = nxt.bbox[0] - current_end
        spaces.append(gap > median_width * 0.65)

    return spaces
