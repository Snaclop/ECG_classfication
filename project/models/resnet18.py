"""One-dimensional ResNet18 for full-length ECGs."""
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(in_channels, channels, 3, stride, 1, bias=False),
            nn.BatchNorm1d(channels), nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.skip = nn.Identity() if stride == 1 and in_channels == channels else nn.Sequential(
            nn.Conv1d(in_channels, channels, 1, stride, bias=False), nn.BatchNorm1d(channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.main(x) + self.skip(x))


class ResNet18(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(input_channels, 64, 7, 2, 3, bias=False),
                                  nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(3, 2, 1))
        stages = []
        previous = 64
        for channels in (64, 128, 256, 512):
            stages.extend([BasicBlock(previous, channels, 1 if channels == previous else 2),
                           BasicBlock(channels, channels)])
            previous = channels
        self.blocks = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(512, 5)

    def forward(self, x):
        return self.classifier(self.pool(self.blocks(self.stem(x))).flatten(1))
