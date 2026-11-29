"""Predict five independent ECG labels with a saved best checkpoint."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from common.baseline_checkpoint import load_predictor, write_json
from common.baseline_data import CLASSES, MANIFESTS, ROOT, RUNS, model_input, read_manifest, read_waveform


def predict_record(checkpoint_path, waveform_path):
    path = Path(waveform_path)
    waveform = read_waveform(path, "npy" if path.suffix == ".npy" else "wfdb")
    model, checkpoint = load_predictor(checkpoint_path)
    values = model_input(waveform, checkpoint["model_spec"]["name"])
    with torch.inference_mode():
        probabilities = model(torch.from_numpy(values)[None].to("cuda")).sigmoid()[0].tolist()
    thresholds = checkpoint["thresholds"]
    return {"waveform": str(path), "model": checkpoint["model_spec"], "epoch": checkpoint["epoch"],
            "probabilities": dict(zip(CLASSES, probabilities)), "thresholds": dict(zip(CLASSES, thresholds)),
            "predicted_labels": [c for c, p, t in zip(CLASSES, probabilities, thresholds) if p >= t]}


def main():
    checkpoint = RUNS / "waveform/best.pt"
    waveform_path = ROOT / read_manifest(MANIFESTS / "validation.csv")[0]["waveform_path"]
    result = predict_record(checkpoint, waveform_path)
    write_json(result, checkpoint.parent / "prediction.json")
    print(result)


if __name__ == "__main__":
    main()
