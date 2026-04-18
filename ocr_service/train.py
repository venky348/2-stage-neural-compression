from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from ocr_service.cnn_model import CharacterClassifierCNN, DocumentDenoiserCNN
from ocr_service.dataset import (
    DEFAULT_CHARSET,
    CleanDocumentCharacterDataset,
    DocumentDenoisingDataset,
    SyntheticCharacterDataset,
)
from ocr_service.line_dataset import NoisyLineOCRDataset, collate_line_batch
from ocr_service.model import CRNN
from ocr_service.sequence_utils import SEQUENCE_CHARSET, build_vocabulary, greedy_ctc_decode


NOISY_DIR = "data/Hackathon Case 2 Data/SimulatedNoisyOffice/simulated_noisy_images_grayscale"
CLEAN_DIR = "data/Hackathon Case 2 Data/SimulatedNoisyOffice/clean_images_grayscale"
MODEL_DIR = Path("models")
CRNN_BEST_PATH = MODEL_DIR / "ocr_crnn.pth"
CRNN_LAST_PATH = MODEL_DIR / "ocr_crnn_last.pth"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_denoiser(epochs: int, batch_size: int, learning_rate: float):
    dataset = DocumentDenoisingDataset(NOISY_DIR, CLEAN_DIR)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    device = get_device()
    model = DocumentDenoiserCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for noisy, clean in loader:
            noisy = noisy.to(device)
            clean = clean.to(device)
            optimizer.zero_grad()
            output = model(noisy)
            loss = criterion(output, clean)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        print(f"[denoiser] epoch={epoch + 1}/{epochs} loss={total_loss / max(1, len(loader)):.4f}")

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / "ocr_cnn.pth")
    print(f"saved {MODEL_DIR / 'ocr_cnn.pth'}")


def train_classifier(epochs: int, batch_size: int, learning_rate: float, samples_per_class: int):
    dataset = SyntheticCharacterDataset(samples_per_class=samples_per_class)
    train_size = int(len(dataset) * 0.9)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    device = get_device()
    model = CharacterClassifierCNN(num_classes=len(DEFAULT_CHARSET)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = 0.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        accuracy = evaluate_classifier(model, val_loader, device)
        best_accuracy = max(best_accuracy, accuracy)
        print(f"[classifier] epoch={epoch + 1}/{epochs} loss={total_loss / max(1, len(train_loader)):.4f} val_acc={accuracy:.4f}")

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / "character_classifier.pth")
    print(f"saved {MODEL_DIR / 'character_classifier.pth'} best_val_acc={best_accuracy:.4f}")


def fine_tune_classifier_on_clean_documents(epochs: int, batch_size: int, learning_rate: float):
    dataset = CleanDocumentCharacterDataset(CLEAN_DIR)
    train_size = int(len(dataset) * 0.9)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    device = get_device()
    model = CharacterClassifierCNN(num_classes=len(DEFAULT_CHARSET)).to(device)
    checkpoint = MODEL_DIR / "character_classifier.pth"
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        print(f"[classifier-document] loaded existing weights from {checkpoint}")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = 0.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        accuracy = evaluate_classifier(model, val_loader, device)
        best_accuracy = max(best_accuracy, accuracy)
        print(
            f"[classifier-document] epoch={epoch + 1}/{epochs} "
            f"loss={total_loss / max(1, len(train_loader)):.4f} val_acc={accuracy:.4f}"
        )

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    print(f"saved {checkpoint} best_val_acc={best_accuracy:.4f}")


def evaluate_classifier(model: CharacterClassifierCNN, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.numel())
    return correct / max(1, total)


def evaluate_crnn(model: CRNN, loader: DataLoader, device: torch.device) -> float:
    _, index_to_char = build_vocabulary()
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, _, _, _, texts in loader:
            images = images.to(device)
            logits = model(images)
            for prediction, target_text in zip(logits.cpu(), texts):
                decoded = greedy_ctc_decode(prediction.unsqueeze(0), index_to_char)
                correct += int(decoded == target_text)
                total += 1
    return correct / max(1, total)


def train_crnn(epochs: int, batch_size: int, learning_rate: float):
    dataset = NoisyLineOCRDataset(NOISY_DIR, CLEAN_DIR)
    train_size = int(len(dataset) * 0.9)
    val_size = len(dataset) - train_size
    split_generator = torch.Generator().manual_seed(7)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=split_generator)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_line_batch)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_line_batch)
    device = get_device()
    char_to_index, _ = build_vocabulary()
    model = CRNN(num_classes=len(char_to_index) + 1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    best_accuracy = 0.0
    best_epoch = 0

    MODEL_DIR.mkdir(exist_ok=True)
    print(
        f"[crnn] dataset_size={len(dataset)} train_lines={len(train_dataset)} "
        f"val_lines={len(val_dataset)} checkpoint={CRNN_BEST_PATH}"
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, targets, input_lengths, target_lengths, _ in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            input_lengths = input_lengths.to(device)
            target_lengths = target_lengths.to(device)

            optimizer.zero_grad()
            log_probs = model(images).permute(1, 0, 2)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        accuracy = evaluate_crnn(model, val_loader, device)
        if accuracy >= best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch + 1
            torch.save(model.state_dict(), CRNN_BEST_PATH)
        print(f"[crnn] epoch={epoch + 1}/{epochs} loss={total_loss / max(1, len(train_loader)):.4f} val_line_acc={accuracy:.4f}")

    torch.save(model.state_dict(), CRNN_LAST_PATH)
    print(
        f"saved best={CRNN_BEST_PATH} best_val_line_acc={best_accuracy:.4f} best_epoch={best_epoch}; "
        f"saved last={CRNN_LAST_PATH}"
    )


def main():
    parser = argparse.ArgumentParser(description="Train OCR models for the two-stage pipeline.")
    parser.add_argument("--mode", choices=["denoiser", "classifier", "classifier-document", "crnn", "all"], default="all")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--samples-per-class", type=int, default=120)
    args = parser.parse_args()

    if args.mode in {"denoiser", "all"}:
        train_denoiser(args.epochs, min(args.batch_size, 8), args.lr)
    if args.mode in {"classifier", "all"}:
        train_classifier(args.epochs, args.batch_size, args.lr, args.samples_per_class)
    if args.mode in {"classifier-document", "all"}:
        fine_tune_classifier_on_clean_documents(args.epochs, args.batch_size, args.lr * 0.5)
    if args.mode in {"crnn", "all"}:
        train_crnn(args.epochs, min(args.batch_size, 16), args.lr * 0.5)


if __name__ == "__main__":
    main()
