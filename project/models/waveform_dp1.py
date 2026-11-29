"""ResNet18 for concatenated waveforms and DP1 events."""
from models.resnet18 import ResNet18


class WaveformDP1ResNet18(ResNet18):
    input_channels = 24

    def __init__(self):
        super().__init__(self.input_channels)
