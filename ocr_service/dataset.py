import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np
import cv2

class OCRDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, transform=None):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.transform = transform

        self.files = sorted(os.listdir(noisy_dir))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]

        noisy_path = os.path.join(self.noisy_dir, file_name)
        clean_path = os.path.join(self.clean_dir, file_name)

        noisy = cv2.imread(noisy_path, 0)
        clean = cv2.imread(clean_path, 0)

        noisy = cv2.resize(noisy, (128, 32))
        clean = cv2.resize(clean, (128, 32))

        noisy = noisy / 255.0
        clean = clean / 255.0

        noisy = torch.tensor(noisy, dtype=torch.float32).unsqueeze(0)
        clean = torch.tensor(clean, dtype=torch.float32).unsqueeze(0)

        return noisy, clean