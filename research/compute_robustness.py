"""Score a fixed holdout sample under synthetic distortions.

Distortions are not given human quality labels. The output is how the
fine-tuned scores move. It is not a second labeled dataset.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from secondsight.data import index_images
from secondsight.labels import LABELS, load_annotations
from secondsight.model import load_checkpoint
from secondsight.preprocess import imagenet_tensor
from secondsight.train import device_of

OUT = ROOT / "research" / "figures" / "robustness"


def score(model, image, device):
    batch = imagenet_tensor(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probability = torch.sigmoid(model(batch))[0].detach().cpu().numpy()
    return {label: float(probability[index]) for index, label in enumerate(LABELS)}


def main() -> None:
    device = device_of()
    model, _ = load_checkpoint(ROOT / "checkpoints" / "finetuned.pt", device)
    annotations = load_annotations(ROOT / "data" / "annotations")
    images = index_images(ROOT / "data" / "images")
    names = [row["image"] for row in annotations["holdout"] if row["image"] in images][:40]
    shifts = {label: [] for label in ("darker", "brighter", "blur")}
    for name in names:
        image = Image.open(images[name]).convert("RGB")
        base = score(model, image, device)
        variants = {
            "darker": ImageEnhance.Brightness(image).enhance(0.45),
            "brighter": ImageEnhance.Brightness(image).enhance(1.8),
            "blur": image.filter(ImageFilter.GaussianBlur(radius=3)),
        }
        for key, variant in variants.items():
            changed = score(model, variant, device)
            shifts[key].append({label: changed[label] - base[label] for label in LABELS})
    summary = {}
    for key, rows in shifts.items():
        summary[key] = {
            label: float(np.mean([row[label] for row in rows])) for label in LABELS
        }
    summary["sample_size"] = len(names)
    summary["sample"] = "first 40 historical-holdout filenames that are on disk, not a random sample"
    summary["checkpoint"] = "checkpoints/finetuned.pt"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "score_shifts.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
