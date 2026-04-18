import os
import cv2
import torch
from torch.utils.data import Dataset

def get_prefix(filename):
    # Fontftm_Noisef_VA.png → Fontftm
    return filename.split("_")[0]

class OCRDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir

        self.noisy_files = sorted(os.listdir(noisy_dir))
        self.clean_files = sorted(os.listdir(clean_dir))

        # build prefix map for clean images
        self.clean_map = {}
        for f in self.clean_files:
            self.clean_map[get_prefix(f)] = f

        # match noisy → clean by prefix
        self.pairs = []

        for nf in self.noisy_files:
            prefix = get_prefix(nf)
            if prefix in self.clean_map:
                self.pairs.append((nf, self.clean_map[prefix]))

        print(f"[DATASET] Noisy files: {len(self.noisy_files)}")
        print(f"[DATASET] Clean files: {len(self.clean_files)}")
        print(f"[DATASET] Matched pairs: {len(self.pairs)}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        noisy_name, clean_name = self.pairs[idx]

        noisy_path = os.path.join(self.noisy_dir, noisy_name)
        clean_path = os.path.join(self.clean_dir, clean_name)

        noisy = cv2.imread(noisy_path, 0)
        clean = cv2.imread(clean_path, 0)

        if noisy is None or clean is None:
            raise ValueError(f"Corrupt: {noisy_name}, {clean_name}")

        noisy = cv2.resize(noisy, (128, 32))
        clean = cv2.resize(clean, (128, 32))

        noisy = torch.tensor(noisy / 255.0, dtype=torch.float32).unsqueeze(0)
        clean = torch.tensor(clean / 255.0, dtype=torch.float32).unsqueeze(0)

        return noisy, clean