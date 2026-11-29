"""Fetch the official PTB-XL 500 Hz records and the two-channel NSTDB bw recording."""
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PTB_URL = "https://physionet.org/content/ptb-xl/get-zip/1.0.3/"
NOISE_URL = "https://physionet.org/files/nstdb/1.0.0"
METADATA = {"LICENSE.txt", "ptbxl_database.csv", "scp_statements.csv"}


def fetch(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "ECG-course-project/1.0"})
    with urllib.request.urlopen(req, timeout=120) as response, path.open("wb") as target:
        shutil.copyfileobj(response, target)


def main():
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    ptb = raw / "ptb-xl-1.0.3"
    if not ptb.is_dir():
        with tempfile.TemporaryDirectory(dir=raw) as tmp:
            work = Path(tmp)
            archive = work / "source.zip"
            fetch(PTB_URL, archive)
            with zipfile.ZipFile(archive) as source:
                for member in source.infolist():
                    parts = member.filename.split("/")[1:]
                    if member.is_dir() or not parts or ".." in parts:
                        continue
                    if parts[0] != "records500" and "/".join(parts) not in METADATA:
                        continue
                    dest = work.joinpath(ptb.name, *parts)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(member) as src, dest.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
            (work / ptb.name).rename(ptb)
    noise = raw / "nstdb-1.0.0"
    noise.mkdir(exist_ok=True)
    for name in ("bw.hea", "bw.dat"):
        dest = noise / name
        if not dest.is_file():
            partial = dest.with_suffix(dest.suffix + ".part")
            fetch(f"{NOISE_URL}/{name}", partial)
            partial.replace(dest)
    print(f"Data sources: {ptb}, {noise}")


if __name__ == "__main__":
    main()
