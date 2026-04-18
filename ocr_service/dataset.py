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

from ocr_service.preprocess import CHAR_INPUT_SIZE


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
