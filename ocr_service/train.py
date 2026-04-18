import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader

from ocr_service.dataset import OCRDataset
from ocr_service.cnn_model import OCRCNN

# -----------------------
# Paths (adjust if needed)
# -----------------------
NOISY_DIR = "data/Hackathon Case 2 Data/SimulatedNoisyOffice/simulated_noisy_images_grayscale"
CLEAN_DIR = "data/Hackathon Case 2 Data/SimulatedNoisyOffice/clean_images_grayscale"

# -----------------------
# Dataset + Loader
# -----------------------
dataset = OCRDataset(NOISY_DIR, CLEAN_DIR)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# -----------------------
# Model
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = OCRCNN().to(device)

# -----------------------
# Loss + Optimizer
# -----------------------
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# -----------------------
# Training loop
# -----------------------
EPOCHS = 5  # keep small for hackathon

for epoch in range(EPOCHS):
    total_loss = 0

    for noisy, clean in loader:
        noisy = noisy.to(device)
        clean = clean.to(device)

        optimizer.zero_grad()

        output = model(noisy)
        loss = criterion(output, clean)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss:.4f}")

# -----------------------
# Save model
# -----------------------
torch.save(model.state_dict(), "models/ocr_cnn.pth")

print("Training complete. Model saved.")