"""ResNet18 for first-order DP events."""
from models.resnet18 import ResNet18


class DP1ResNet18(ResNet18):
    input_channels = 12

    def __init__(self):
        super().__init__(self.input_channels)
