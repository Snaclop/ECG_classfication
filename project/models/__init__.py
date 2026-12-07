"""Single-backbone ECG models, named by input representation."""
from models.waveform import WaveformResNet18
from models.dp1 import DP1ResNet18
from models.waveform_dp1 import WaveformDP1ResNet18
from models.waveform_dp1_dp2 import WaveformDP1DP2ResNet18

MODELS = {
    "waveform": WaveformResNet18,
    "dp1": DP1ResNet18,
    "waveform_dp1": WaveformDP1ResNet18,
    "waveform_dp1_dp2": WaveformDP1DP2ResNet18,
}


def build_model(name):
    model = MODELS[name]()
    return model, {"name": name, "architecture": "resnet18_1d",
                   "input_channels": model.input_channels, "smoothing": "centered_mean3_edge"}
