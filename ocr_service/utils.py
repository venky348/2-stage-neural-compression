from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import re
import torch

from ocr_service.cnn_model import CharacterClassifierCNN, DocumentDenoiserCNN
from ocr_service.dataset import DEFAULT_CHARSET
from ocr_service.model import CRNN
from ocr_service.preprocess import (
    binarize_document,
    decode_image,
    find_line_boxes,
    normalize,
    normalize_document_background,
    postprocess_denoised_image,
    prepare_denoiser_input,
)
from ocr_service.segmentation import estimate_spaces, segment_document
from ocr_service.sequence_utils import SEQUENCE_INPUT_WIDTH, build_vocabulary, greedy_ctc_decode, prepare_line_image

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None


DEFAULT_MODEL_DIR = Path("models")
DEFAULT_DENOISER_PATH = DEFAULT_MODEL_DIR / "ocr_cnn.pth"
DEFAULT_CLASSIFIER_PATH = DEFAULT_MODEL_DIR / "character_classifier.pth"
DEFAULT_CRNN_PATH = DEFAULT_MODEL_DIR / "ocr_crnn.pth"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_denoiser(device: torch.device, model_path: os.PathLike[str] | str = DEFAULT_DENOISER_PATH) -> DocumentDenoiserCNN | None:
    model_path = Path(model_path)
    if not model_path.exists():
        return None
    model = DocumentDenoiserCNN().to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_classifier(
    device: torch.device,
    charset: str = DEFAULT_CHARSET,
    model_path: os.PathLike[str] | str = DEFAULT_CLASSIFIER_PATH,
) -> CharacterClassifierCNN | None:
    model_path = Path(model_path)
    if not model_path.exists():
        return None
    model = CharacterClassifierCNN(num_classes=len(charset)).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_crnn(device: torch.device, model_path: os.PathLike[str] | str = DEFAULT_CRNN_PATH) -> CRNN | None:
    model_path = Path(model_path)
    if not model_path.exists():
        return None
    char_to_index, _ = build_vocabulary()
    model = CRNN(num_classes=len(char_to_index) + 1).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def denoise_document(image: np.ndarray, model: DocumentDenoiserCNN | None, device: torch.device) -> np.ndarray:
    if model is None:
        return cv2.fastNlMeansDenoising(image, None, h=12, templateWindowSize=7, searchWindowSize=21)

    tensor = torch.tensor(prepare_denoiser_input(image), dtype=torch.float32, device=device)
    with torch.no_grad():
        output = model(tensor).squeeze().detach().cpu().numpy()
    return postprocess_denoised_image(output, image.shape)


def classify_characters(
    binary_image: np.ndarray,
    classifier: CharacterClassifierCNN | None,
    device: torch.device,
    charset: str = DEFAULT_CHARSET,
) -> tuple[str, int, int]:
    if classifier is None:
        return "", 0, 0

    lines = segment_document(binary_image)
    line_texts: list[str] = []
    total_chars = 0

    for line in lines:
        if not line.characters:
            continue
        spaces = estimate_spaces(line.characters)
        chars: list[str] = []

        for idx, character in enumerate(line.characters):
            tensor = torch.tensor(normalize(character.image)[None, None, :, :], dtype=torch.float32, device=device)
            with torch.no_grad():
                logits = classifier(tensor)
                pred = int(torch.argmax(logits, dim=1).item())
            chars.append(charset[pred])
            total_chars += 1
            if idx < len(spaces) and spaces[idx]:
                chars.append(" ")

        line_texts.append("".join(chars).strip())

    text = "\n".join(line for line in line_texts if line)
    return text.strip(), len(lines), total_chars


def tesseract_ocr(image: np.ndarray) -> str:
    if pytesseract is None:
        return ""
    config = "--psm 6"
    return pytesseract.image_to_string(image, config=config).strip()


def score_ocr_text(text: str) -> float:
    stripped = text.strip()
    if not stripped:
        return 0.0

    words = re.findall(r"[A-Za-z]{2,}", stripped)
    punctuation_penalty = len(re.findall(r"[@#%^*_=+<>~`{}\\|]", stripped))
    newline_bonus = stripped.count("\n") * 0.5
    alpha_ratio = sum(char.isalpha() or char.isspace() for char in stripped) / max(1, len(stripped))
    average_word_length = (sum(len(word) for word in words) / len(words)) if words else 0.0

    return (len(words) * 1.5) + (alpha_ratio * 20.0) + average_word_length + newline_bonus - (punctuation_penalty * 2.0)


def is_usable_line(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 4:
        return False
    alpha_count = sum(char.isalpha() for char in stripped)
    alnum_count = sum(char.isalnum() for char in stripped)
    alpha_ratio = alpha_count / max(1, len(stripped))
    alnum_ratio = alnum_count / max(1, len(stripped))
    repeated_symbol_ratio = sum(not char.isalnum() and not char.isspace() for char in stripped) / max(1, len(stripped))
    return alpha_ratio >= 0.35 and alnum_ratio >= 0.45 and repeated_symbol_ratio <= 0.35


def recognize_lines_crnn(image: np.ndarray, model: CRNN | None, device: torch.device) -> tuple[str, int, int]:
    if model is None:
        return "", 0, 0

    _, index_to_char = build_vocabulary()
    normalized_image = normalize_document_background(image)
    binary = binarize_document(normalized_image)
    line_boxes = find_line_boxes(binary)
    outputs: list[str] = []
    total_chars = 0

    for x, y, w, h in line_boxes:
        crop = normalized_image[y : y + h, x : x + w]
        prepared = prepare_line_image(crop, target_width=SEQUENCE_INPUT_WIDTH)
        tensor = torch.tensor(prepared, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
        decoded = greedy_ctc_decode(logits, index_to_char)
        if decoded and is_usable_line(decoded):
            outputs.append(decoded)
            total_chars += len(decoded)

    return "\n".join(outputs).strip(), len(line_boxes), total_chars


def build_tesseract_image(original: np.ndarray, denoised: np.ndarray) -> np.ndarray:
    baseline = cv2.medianBlur(original, 3)
    normalized_original = normalize_document_background(baseline)
    normalized_denoised = normalize_document_background(denoised)

    # Combine stable stroke detail from the original with smoother background removal
    # from the denoised reconstruction.
    blended = cv2.addWeighted(normalized_original, 0.7, normalized_denoised, 0.3, 0.0)
    return np.clip(blended, 0, 255).astype(np.uint8)


def run_ocr(
    image_bytes: bytes,
    denoiser: DocumentDenoiserCNN | None,
    classifier: CharacterClassifierCNN | None,
    crnn: CRNN | None,
    device: torch.device,
    decoder: Literal["cnn", "tesseract", "hybrid"] = "cnn",
) -> dict:
    original = decode_image(image_bytes)
    denoised = denoise_document(original, denoiser, device)
    binary = binarize_document(denoised)
    segmented_lines = segment_document(binary)
    cnn_text, line_count, char_count = recognize_lines_crnn(original, crnn, device)
    line_count = line_count or len(segmented_lines)
    tesseract_text = ""
    cnn_is_usable = bool(cnn_text and char_count >= 24)

    if decoder == "cnn":
        final_text = cnn_text or ""
        backend = "cnn"
    elif decoder == "tesseract":
        tesseract_ready = build_tesseract_image(original, denoised)
        tesseract_text = tesseract_ocr(tesseract_ready)
        final_text = tesseract_text or cnn_text
        backend = "tesseract"
    else:
        tesseract_ready = build_tesseract_image(original, denoised)
        tesseract_text = tesseract_ocr(tesseract_ready)
        cnn_score = score_ocr_text(cnn_text)
        tesseract_score = score_ocr_text(tesseract_text)
        cnn_is_usable = bool(cnn_text and char_count >= 24 and cnn_score >= tesseract_score)
        final_text = cnn_text if cnn_is_usable else (tesseract_text or cnn_text)
        backend = "hybrid-cnn-primary" if cnn_is_usable else "hybrid-fallback-tesseract"

    return {
        "text": final_text.strip() or "NO_TEXT_DETECTED",
        "backend_used": backend,
        "lines_detected": line_count,
        "characters_detected": char_count,
        "cnn_text": cnn_text,
        "tesseract_text": tesseract_text,
    }
