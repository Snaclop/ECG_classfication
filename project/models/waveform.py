"""ResNet18 for smoothed ECG waveforms."""
from models.resnet18 import ResNet18


class WaveformResNet18(ResNet18):
    input_channels = 12

    def __init__(self):
        super().__init__(self.input_channels)
