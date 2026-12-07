"""ResNet18 for concatenated waveforms, DP1 events and DP2 events."""
from models.resnet18 import ResNet18


class WaveformDP1DP2ResNet18(ResNet18):
    input_channels = 36

    def __init__(self):
        super().__init__(self.input_channels)
