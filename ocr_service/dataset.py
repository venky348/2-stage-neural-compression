from __future__ import annotations

import os
import random
import string
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import Dataset

from ocr_service.preprocess import CHAR_INPUT_SIZE, binarize_document, normalize_document_background, pad_character

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None


DEFAULT_CHARSET = string.ascii_letters + string.digits + " .,;:!?'-()\"/"


def get_prefix(filename: str) -> str:
    return filename.split("_")[0]


class DocumentDenoisingDataset(Dataset):
    def __init__(self, noisy_dir: str, clean_dir: str):
        self.noisy_dir = Path(noisy_dir)
        self.clean_dir = Path(clean_dir)
        self.noisy_files = sorted(self.noisy_dir.glob("*.png"))
        self.clean_map = {get_prefix(path.name): path for path in self.clean_dir.glob("*.png")}
        self.pairs = [(noisy_path, self.clean_map[get_prefix(noisy_path.name)]) for noisy_path in self.noisy_files if get_prefix(noisy_path.name) in self.clean_map]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        noisy_path, clean_path = self.pairs[idx]
        noisy = cv2.imread(str(noisy_path), cv2.IMREAD_GRAYSCALE)
        clean = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
        noisy = cv2.resize(noisy, (128, 32), interpolation=cv2.INTER_AREA)
        clean = cv2.resize(clean, (128, 32), interpolation=cv2.INTER_AREA)
        noisy_tensor = torch.tensor(noisy / 255.0, dtype=torch.float32).unsqueeze(0)
        clean_tensor = torch.tensor(clean / 255.0, dtype=torch.float32).unsqueeze(0)
        return noisy_tensor, clean_tensor


class SyntheticCharacterDataset(Dataset):
    def __init__(
        self,
        charset: str = DEFAULT_CHARSET,
        samples_per_class: int = 120,
        image_size: int = CHAR_INPUT_SIZE,
        seed: int = 7,
    ):
        self.charset = charset
        self.image_size = image_size
        self.rng = random.Random(seed)
        self.samples: list[tuple[str, int]] = []
        self.index_to_char = list(charset)
        self.char_to_index = {char: idx for idx, char in enumerate(self.index_to_char)}
        self.font_paths = self._discover_fonts()

        for char in self.index_to_char:
            for _ in range(samples_per_class):
                self.samples.append((char, self.char_to_index[char]))

    def _discover_fonts(self) -> list[str]:
        candidates = [
            "/System/Library/Fonts/Supplemental/Courier New.ttf",
            "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
            "/System/Library/Fonts/Supplemental/Courier New Italic.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Baskerville.ttc",
            "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
            "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
            "/System/Library/Fonts/Supplemental/Georgia.ttf",
            "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
        ]
        return [path for path in candidates if os.path.exists(path)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        char, label = self.samples[idx]
        image = self._render_character(char)
        tensor = torch.tensor(image / 255.0, dtype=torch.float32).unsqueeze(0)
        return tensor, label

    def _render_character(self, char: str) -> np.ndarray:
        canvas = Image.new("L", (self.image_size, self.image_size), color=0)
        draw = ImageDraw.Draw(canvas)
        font_path = self.rng.choice(self.font_paths) if self.font_paths else None
        font_size = self.rng.randint(24, 36)
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
        bbox = draw.textbbox((0, 0), char, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        offset_x = self.rng.randint(2, max(2, self.image_size - text_w - 2))
        offset_y = self.rng.randint(2, max(2, self.image_size - text_h - 2))
        draw.text((offset_x, offset_y), char, fill=255, font=font)
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=self.rng.uniform(0.0, 0.8)))

        image = np.array(canvas, dtype=np.uint8)
        if self.rng.random() < 0.8:
            gaussian = np.random.normal(0, self.rng.uniform(3.0, 18.0), image.shape)
            image = np.clip(image + gaussian, 0, 255).astype(np.uint8)
        if self.rng.random() < 0.5:
            image = self._salt_and_pepper(image, amount=self.rng.uniform(0.002, 0.02))
        return image

    def _salt_and_pepper(self, image: np.ndarray, amount: float) -> np.ndarray:
        noisy = image.copy()
        total_pixels = image.shape[0] * image.shape[1]
        salt = int(total_pixels * amount * 0.5)
        pepper = int(total_pixels * amount * 0.5)

        if salt:
            coords = np.random.randint(0, image.shape[0], salt), np.random.randint(0, image.shape[1], salt)
            noisy[coords] = 255
        if pepper:
            coords = np.random.randint(0, image.shape[0], pepper), np.random.randint(0, image.shape[1], pepper)
            noisy[coords] = 0
        return noisy


class CleanDocumentCharacterDataset(Dataset):
    """Character crops extracted from clean corpus pages using Tesseract boxes."""

    def __init__(
        self,
        clean_dir: str,
        charset: str = DEFAULT_CHARSET,
        add_noise: bool = True,
        seed: int = 7,
    ):
        self.clean_dir = Path(clean_dir)
        self.charset = charset
        self.add_noise = add_noise
        self.rng = random.Random(seed)
        self.samples: list[tuple[np.ndarray, int]] = []
        self.char_to_index = {char: idx for idx, char in enumerate(charset)}

        if pytesseract is None:
            raise RuntimeError("pytesseract is required to build the clean document character dataset.")

        for image_path in sorted(self.clean_dir.glob("*.png")):
            self.samples.extend(self._extract_samples(image_path))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        image, label = self.samples[idx]
        augmented = self._augment(image) if self.add_noise else image
        tensor = torch.tensor(augmented / 255.0, dtype=torch.float32).unsqueeze(0)
        return tensor, label

    def _extract_samples(self, image_path: Path) -> list[tuple[np.ndarray, int]]:
        grayscale = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        normalized = normalize_document_background(grayscale)
        binary = binarize_document(normalized)
        h, _ = binary.shape
        boxes = pytesseract.image_to_boxes(normalized, config="--psm 6")
        samples: list[tuple[np.ndarray, int]] = []

        for line in boxes.splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            char = parts[0]
            if char not in self.char_to_index:
                continue
            x1, y1, x2, y2 = map(int, parts[1:5])
            top = max(0, h - y2 - 1)
            bottom = min(h, h - y1 + 1)
            left = max(0, x1 - 1)
            right = min(binary.shape[1], x2 + 1)
            patch = binary[top:bottom, left:right]
            if patch.size == 0 or patch.shape[0] < 4 or patch.shape[1] < 2:
                continue
            samples.append((pad_character(patch), self.char_to_index[char]))

        return samples

    def _augment(self, image: np.ndarray) -> np.ndarray:
        augmented = image.copy()
        if self.rng.random() < 0.8:
            gaussian = np.random.normal(0, self.rng.uniform(2.0, 10.0), augmented.shape)
            augmented = np.clip(augmented + gaussian, 0, 255).astype(np.uint8)
        if self.rng.random() < 0.4:
            amount = self.rng.uniform(0.001, 0.01)
            total_pixels = augmented.shape[0] * augmented.shape[1]
            salt = int(total_pixels * amount * 0.5)
            pepper = int(total_pixels * amount * 0.5)
            if salt:
                coords = np.random.randint(0, augmented.shape[0], salt), np.random.randint(0, augmented.shape[1], salt)
                augmented[coords] = 255
            if pepper:
                coords = np.random.randint(0, augmented.shape[0], pepper), np.random.randint(0, augmented.shape[1], pepper)
                augmented[coords] = 0
        return augmented
