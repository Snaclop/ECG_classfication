"""Train the waveform_dp1 model on the original ECG records."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.baseline_training import train_model
from evaluation.evaluate_baseline import evaluate_model


if __name__ == "__main__":
    train_model("waveform_dp1", epochs=30, batch_size=32)
    evaluate_model("waveform_dp1")
