# model.py
import torch
import torch.nn as nn
from config import NUM_CLASSES, HIDDEN_SIZE, DROPOUT


class CRNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, hidden_size=HIDDEN_SIZE, dropout=DROPOUT):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        # Адаптивный пулинг сжимает высоту до 1, оставляя ширину как есть
        self.pool_h = nn.AdaptiveAvgPool2d((1, None))

        self.rnn = nn.LSTM(
            input_size=512, hidden_size=hidden_size, num_layers=2,
            bidirectional=True, batch_first=True, dropout=dropout if dropout > 0 else 0
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        conv = self.cnn(x)  # (B, 512, 2, W/4)
        conv = self.pool_h(conv)  # (B, 512, 1, W/4)
        conv = conv.squeeze(2)  # (B, 512, W/4)
        conv = conv.permute(0, 2, 1)  # (B, W/4, 512)

        rnn_out, _ = self.rnn(conv)
        rnn_out = self.dropout(rnn_out)
        logits = self.fc(rnn_out)
        return logits.permute(1, 0, 2)  # (T, B, num_classes) для CTCLoss