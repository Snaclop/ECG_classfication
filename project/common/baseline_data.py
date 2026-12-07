"""Shared inputs for training, paired evaluation and single-record prediction."""
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
import wfdb

from common.dp_encoding import encode_dp1, encode_dp2

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
MANIFESTS = ROOT / "data/manifests"
PAIRED = ROOT / "data/derived/test_bw_6db"
RUNS = ROOT / "outputs/resnet18"


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_waveform(path, waveform_format):
    if waveform_format == "wfdb":
        signal, fields = wfdb.rdsamp(str(path), return_res=32)
        if fields["fs"] != 500 or fields["sig_name"] != LEADS or fields["units"] != ["mV"] * 12:
            raise ValueError(f"Unexpected WFDB metadata: {path}")
        waveform = signal.T
    else:
        waveform = np.load(path, allow_pickle=False)
    if waveform.shape != (12, 5000):
        raise ValueError(f"Expected [12,5000] in {path}, got {waveform.shape}")
    return np.ascontiguousarray(waveform, dtype=np.float32)


def smooth3(waveform):
    padded = np.pad(waveform, ((0, 0), (1, 1)), mode="edge")
    # Accumulate in float64 before rounding to float32, including flat segments.
    total = np.add(padded[:, :-2], padded[:, 1:-1], dtype=np.float64)
    return ((total + padded[:, 2:]) / 3).astype(np.float32)


def model_input(waveform, representation):
    smoothed = smooth3(waveform)
    if representation == "waveform":
        return smoothed
    dp1 = encode_dp1(smoothed).astype(np.float32)
    if representation == "dp1":
        return dp1
    if representation == "waveform_dp1":
        return np.concatenate((smoothed, dp1), axis=0)
    if representation == "waveform_dp1_dp2":
        dp2 = encode_dp2(smoothed).astype(np.float32)
        return np.concatenate((smoothed, dp1, dp2), axis=0)
    raise ValueError(f"Unknown input representation: {representation}")


class WaveformDataset(Dataset):
    def __init__(self, rows, representation, root=ROOT):
        self.rows = rows
        self.root = Path(root)
        self.representation = representation

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        waveform = read_waveform(self.root / row["waveform_path"], row["format"])
        inputs = model_input(waveform, self.representation)
        labels = torch.tensor([int(row[c]) for c in CLASSES], dtype=torch.float32)
        return torch.from_numpy(inputs), labels, index
