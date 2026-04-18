import torch
import torch.nn as nn

class CRNN(nn.Module):
    def __init__(self, num_classes):
        super(CRNN, self).__init__()

        # CNN backbone
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2,1)),  # keep width

            nn.Conv2d(256, 512, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(512),

            nn.MaxPool2d((2,1))
        )

        # RNN
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=384,
            num_layers=2,
            bidirectional=True,
            dropout=0.2,
            batch_first=True
        )

        # Output
        self.fc = nn.Linear(768, num_classes)
        self.log_softmax = nn.LogSoftmax(dim=2)

    def forward(self, x):
        x = self.cnn(x)  # (B, C, H, W)

        b, c, h, w = x.size()
        assert h == 1, "Height must be 1"

        x = x.squeeze(2)      # (B, C, W)
        x = x.permute(0, 2, 1)  # (B, W, C)

        x, _ = self.rnn(x)

        x = self.fc(x)  # (B, W, num_classes)

        return self.log_softmax(x)
