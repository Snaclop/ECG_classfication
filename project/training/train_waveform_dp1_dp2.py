"""Train waveform + DP1 + DP2 on original ECGs, then evaluate paired tests."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.baseline_training import train_model
from evaluation.evaluate_baseline import evaluate_model, combine_saved_tables


if __name__ == "__main__":
    train_model("waveform_dp1_dp2", epochs=30, batch_size=32)
    evaluate_model("waveform_dp1_dp2")
    combine_saved_tables()
