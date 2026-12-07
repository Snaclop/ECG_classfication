"""Evaluate completed models on identical pairs and export comparison tables."""
import csv
import io
import json
from itertools import groupby
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader

from common.baseline_checkpoint import atomic_text, load_predictor, write_json
from common.baseline_data import CLASSES, MANIFESTS, PAIRED, RUNS, WaveformDataset, read_manifest
from common.baseline_metrics import classification_metrics
from models import MODELS
from training.baseline_training import collect_predictions


def validate_pairs(rows, originals):
    expected = {row["ecg_id"]: row for row in originals}
    if {row["ecg_id"] for row in rows} != expected.keys():
        raise ValueError("Paired test IDs differ from the official test set")
    for ecg_id, group in groupby(sorted(rows, key=lambda r: r["ecg_id"]), key=lambda r: r["ecg_id"]):
        pair = list(group)
        if len(pair) != 2 or {r["version"] for r in pair} != {"original", "bw_6db"}:
            raise ValueError(f"Incomplete test pair {ecg_id}")
        original = next(row for row in pair if row["version"] == "original")
        if original["waveform_path"] != expected[ecg_id]["waveform_path"]:
            raise ValueError(f"Original waveform path differs for {ecg_id}")
        if any(row[key] != expected[ecg_id][key] for row in pair for key in ["patient_id", *CLASSES]):
            raise ValueError(f"Mismatched labels or patient for {ecg_id}")


def write_table(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(buffer.getvalue(), path)


def evaluate_checkpoint(path, rows, output, batch_size=32):
    model, saved = load_predictor(path)
    name = saved["model_spec"]["name"]
    loader = DataLoader(WaveformDataset(rows, name), batch_size=batch_size, shuffle=False)
    labels, probabilities, indices, _ = collect_predictions(model, loader, torch.device("cuda"))
    thresholds = np.array(saved["thresholds"], dtype=np.float64)
    predicted = probabilities.astype(np.float64) >= thresholds
    ordered = [rows[i] for i in indices]
    versions = np.array([row["version"] for row in ordered])
    reports = {}
    for version in ("original", "bw_6db"):
        mask = versions == version
        reports[version] = classification_metrics(labels[mask], probabilities[mask], thresholds)
    records = []
    for i, row in enumerate(ordered):
        record = {key: row[key] for key in ("ecg_id", "patient_id", "version")}
        for j, label in enumerate(CLASSES):
            record[f"label_{label}"] = int(labels[i, j])
            record[f"probability_{label}"] = float(probabilities[i, j])
            record[f"prediction_{label}"] = int(predicted[i, j])
        records.append(record)
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "predictions.csv", records)
    write_json({"checkpoint": str(path), "epoch": saved["epoch"], "classes": CLASSES,
                "thresholds": thresholds.tolist(), "threshold_source": saved["threshold_source"],
                "conditions": reports}, output / "metrics.json")
    return reports


def comparison(name, reports):
    macro, detail = [], []
    clean, noisy = reports["original"], reports["bw_6db"]
    for label in ["macro", *CLASSES]:
        a = clean["macro"] if label == "macro" else clean["per_class"][label]
        b = noisy["macro"] if label == "macro" else noisy["per_class"][label]
        for metric in clean["macro"]:
            left, right = a[metric], b[metric]
            values = {"metric": metric, "original": left, "bw_6db": right,
                      "drop": left - right if left is not None and right is not None else None}
            if label == "macro":
                macro.append({"model": name, **values})
            else:
                detail.append({"model": name, "label": label, "positives": a["positives"], **values})
    return macro, detail


def evaluate_model(name):
    rows = read_manifest(PAIRED / "test.csv")
    validate_pairs(rows, read_manifest(MANIFESTS / "test.csv"))
    output = RUNS / "evaluation" / name
    reports = evaluate_checkpoint(RUNS / name / "best.pt", rows, output)
    averages, classes = comparison(name, reports)
    write_table(output / "macro_comparison.csv", averages)
    write_table(output / "per_class_comparison.csv", classes)
    print(f"Paired test | {name} | {len(rows) // 2} ECG pairs | drop = original - bw_6db")
    print(f"{'label':<8}{'metric':<11}{'original':>12}{'bw_6db':>12}{'drop':>12}")
    for row in [*classes, *averages]:
        values = ["N/A" if row[key] is None else f"{row[key]:.4f}"
                  for key in ("original", "bw_6db", "drop")]
        print(f"{row.get('label', 'macro'):<8}{row['metric']:<11}" + "".join(f"{v:>12}" for v in values))
    print(f"Saved paired test tables to {output}", flush=True)
    return averages, classes


def combine_saved_tables():
    """Combine available paired evaluations; reject partially saved model tables."""
    macro, detail = [], []
    for name in MODELS:
        output = RUNS / "evaluation" / name
        tables = [output / "macro_comparison.csv", output / "per_class_comparison.csv"]
        if not any(path.exists() for path in tables):
            print(f"{name}: no saved paired tables; omitted from combined results")
            continue
        if not all(path.is_file() for path in tables):
            raise ValueError(f"Incomplete saved paired tables: {output}")
        for filename, destination, expected_rows in (
            ("macro_comparison.csv", macro, 5),
            ("per_class_comparison.csv", detail, 25),
        ):
            with (output / filename).open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != expected_rows or {row["model"] for row in rows} != {name}:
                raise ValueError(f"Invalid saved paired table: {output / filename}")
            destination.extend(rows)
    if not macro:
        print("No saved paired evaluations to combine.")
        return macro, detail
    output = RUNS / "evaluation"
    write_table(output / "macro_comparison.csv", macro)
    write_table(output / "per_class_comparison.csv", detail)
    return macro, detail


def main():
    torch.set_num_threads(4)
    macro, detail = [], []
    for name in MODELS:
        run = RUNS / name
        config = run / "config.json"
        if not config.exists():
            print(f"{name}: training has not started")
            continue
        target = json.loads(config.read_text(encoding="utf-8"))["epochs"]
        history = run / "history.jsonl"
        entries = history.read_text(encoding="utf-8").splitlines() if history.exists() else []
        epoch = json.loads(entries[-1])["epoch"] if entries else 0
        if epoch < target:
            print(f"{name}: {epoch}/{target} epochs completed; final test pending")
            continue
        averages, classes = evaluate_model(name)
        macro.extend(averages)
        detail.extend(classes)
    if macro:
        combine_saved_tables()


if __name__ == "__main__":
    main()
