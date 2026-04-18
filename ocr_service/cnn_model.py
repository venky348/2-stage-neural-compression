import torch
import torch.nn as nn
import torch.nn.functional as F

class OCRCNN(nn.Module):
    def __init__(self):
        super(OCRCNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        # 🔥 FIX: use adaptive pooling instead of hardcoding
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 16))

        self.fc1 = nn.Linear(128 * 8 * 16, 256)
        self.fc2 = nn.Linear(256, 128 * 32)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))

        x = self.adaptive_pool(x)  # 🔥 fixes size issue

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))

        x = x.view(-1, 1, 32, 128)

        return x