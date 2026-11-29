"""Generate one reproducible 6 dB baseline-wander counterpart per fold-10 ECG."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.signal import resample_poly
import wfdb

from common.baseline_data import LEADS, ROOT, MANIFESTS, PAIRED, read_manifest, read_waveform


def add_wander(clean, segment):
    noise = resample_poly(segment.T, 25, 18, axis=1, padtype="reflect")
    noise -= noise.mean(axis=1, keepdims=True)
    rms = noise.std(axis=1, keepdims=True)
    if np.any(rms == 0):
        raise ValueError("Constant noise segment")
    normalized = np.repeat(noise / rms, 6, axis=0)
    amplitude = clean.std(axis=1, dtype=np.float64, keepdims=True)
    flat = np.ptp(clean, axis=1) == 0
    amplitude[flat] = 0
    noisy = clean + normalized * amplitude * 10 ** (-6 / 20)
    return noisy.astype(np.float32), ",".join(LEADS[i] for i in np.flatnonzero(flat))


def main():
    rows = sorted(read_manifest(MANIFESTS / "test.csv"), key=lambda row: int(row["ecg_id"]))
    begin, end = json.loads((MANIFESTS / "noise_splits.json").read_text())["bw"]["test"]
    noise = wfdb.rdrecord(str(ROOT / "data/raw/nstdb-1.0.0/bw"), sampfrom=begin, sampto=end).p_signal
    rng = np.random.default_rng(42)
    PAIRED.parent.mkdir(parents=True, exist_ok=True)
    if PAIRED.exists():
        raise FileExistsError(PAIRED)
    with TemporaryDirectory(dir=PAIRED.parent) as temp:
        stage = Path(temp) / PAIRED.name
        (stage / "waveforms").mkdir(parents=True)
        fields = [*rows[0], "snr_db", "bw_start_360", "flat_leads"]
        with (stage / "test.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                offset = int(rng.integers(0, len(noise) - 3600 + 1))
                clean = read_waveform(ROOT / row["waveform_path"], "wfdb")
                noisy, flat = add_wander(clean, noise[offset:offset + 3600])
                filename = Path("waveforms") / f"{int(row['ecg_id']):05d}.npy"
                np.save(stage / filename, noisy, allow_pickle=False)
                writer.writerow(row)
                writer.writerow(dict(row, version="bw_6db", format="npy", snr_db=6,
                                     bw_start_360=begin + offset, flat_leads=flat,
                                     waveform_path=(PAIRED.relative_to(ROOT) / filename).as_posix()))
        stage.rename(PAIRED)
    print(f"{len(rows)} pairs: {PAIRED}")


if __name__ == "__main__":
    main()
