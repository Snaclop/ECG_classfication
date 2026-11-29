"""Create the five-label PTB-XL folds and the held-out baseline-wander interval."""
import ast
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import wfdb
from common.baseline_data import CLASSES, ROOT, MANIFESTS


def main():
    ptb = Path("data/raw/ptb-xl-1.0.3")
    frame = pd.read_csv(ROOT / ptb / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(ROOT / ptb / "scp_statements.csv", index_col=0)
    mapping = statements.loc[statements.diagnostic == 1, "diagnostic_class"].dropna().to_dict()
    labels = frame.scp_codes.map(lambda codes: {mapping[c] for c in ast.literal_eval(codes) if c in mapping})
    labeled = labels.map(bool)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    frame.loc[~labeled, ["patient_id", "strat_fold", "scp_codes"]].to_csv(MANIFESTS / "excluded_no_target.csv")
    manifest = frame.loc[labeled, ["patient_id", "strat_fold"]].copy()
    manifest["patient_id"] = manifest.patient_id.astype(int)
    manifest["waveform_path"] = ptb.as_posix() + "/" + frame.loc[labeled, "filename_hr"]
    manifest["format"] = "wfdb"
    manifest["version"] = "original"
    for label in CLASSES:
        manifest[label] = labels[labeled].map(lambda values: int(label in values))
    for name, folds in (("train", range(1, 9)), ("validation", [9]), ("test", [10])):
        rows = manifest[manifest.strat_fold.isin(folds)]
        rows.to_csv(MANIFESTS / f"{name}.csv")
        print(name, len(rows))
    noise = wfdb.rdheader(str(ROOT / "data/raw/nstdb-1.0.0/bw"))
    begin = int(0.8 * noise.sig_len) + int(10 * noise.fs)
    interval = {"fs": noise.fs, "test": [begin, noise.sig_len]}
    (MANIFESTS / "noise_splits.json").write_text(json.dumps({"bw": interval}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
