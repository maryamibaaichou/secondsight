"""Download VizWiz quality annotations and the train/val image archives.

The archives are large and are not committed. Safe to re-run: curl resumes
a partial file.
"""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIPS = ROOT / "data" / "zips"
ANNOTATIONS = ROOT / "data" / "annotations"
IMAGES = ROOT / "data" / "images"

FILES = {
    "annotations.zip": "https://vizwiz.cs.colorado.edu/VizWiz_final/image_quality/annotations.zip",
    "train.zip": "https://vizwiz.cs.colorado.edu/VizWiz_final/images/train.zip",
    "val.zip": "https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip",
}


def fetch(name: str, url: str) -> Path:
    ZIPS.mkdir(parents=True, exist_ok=True)
    destination = ZIPS / name
    subprocess.run(
        ["curl", "-fL", "--retry", "5", "--retry-all-errors", "-C", "-", "-o", str(destination), url],
        check=True,
    )
    return destination


def unzip(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(destination)


def main() -> None:
    annotation_zip = fetch("annotations.zip", FILES["annotations.zip"])
    if not (ANNOTATIONS / "train.json").exists():
        unzip(annotation_zip, ANNOTATIONS)
    for name in ("train.zip", "val.zip"):
        archive = fetch(name, FILES[name])
        marker = IMAGES / f".{name}.unpacked"
        if not marker.exists():
            print(f"unpacking {name}")
            unzip(archive, IMAGES)
            marker.write_text("unpacked\n")
    print("VizWiz files are ready")


if __name__ == "__main__":
    main()
