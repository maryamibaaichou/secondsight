"""Unpack the VizWiz archives once they are complete, then train and evaluate."""

from __future__ import annotations

import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIPS = ROOT / "data" / "zips"
IMAGES = ROOT / "data" / "images"
PYTHON = ROOT / ".venv" / "bin" / "python"


def archive_ready(name: str) -> bool:
    path = ZIPS / name
    if not path.exists() or path.stat().st_size < 1_000_000:
        return False
    try:
        with zipfile.ZipFile(path) as bundle:
            return len(bundle.namelist()) > 100
    except zipfile.BadZipFile:
        return False


def torch_ready() -> bool:
    if not PYTHON.exists():
        return False
    result = subprocess.run([str(PYTHON), "-c", "import torch, torchvision"], capture_output=True)
    return result.returncode == 0


def unpack() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    for name in ("train.zip", "val.zip"):
        marker = IMAGES / f".{name}.unpacked"
        if marker.exists():
            continue
        print(f"unpacking {name}", flush=True)
        subprocess.check_call(["unzip", "-q", "-n", str(ZIPS / name), "-d", str(IMAGES)])
        marker.write_text("unpacked\n")


def main() -> None:
    while not (archive_ready("train.zip") and archive_ready("val.zip")):
        train = (ZIPS / "train.zip").stat().st_size if (ZIPS / "train.zip").exists() else 0
        val = (ZIPS / "val.zip").stat().st_size if (ZIPS / "val.zip").exists() else 0
        print(f"waiting for archives train={train} val={val}", flush=True)
        time.sleep(60)
    while not torch_ready():
        print("waiting for the training environment", flush=True)
        time.sleep(30)
    unpack()
    train_cmd = [str(PYTHON), "-m", "secondsight.train"]
    code = subprocess.call(train_cmd, cwd=ROOT)
    if code != 0:
        print("retrying training with batch size 16", flush=True)
        code = subprocess.call(train_cmd + ["--batch-size", "16"], cwd=ROOT)
    if code != 0:
        sys.exit(code)
    subprocess.check_call([str(PYTHON), "-m", "secondsight.evaluate"], cwd=ROOT)
    print("EXPERIMENT_DONE", flush=True)


if __name__ == "__main__":
    main()
