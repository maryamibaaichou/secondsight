"""Score the short hard and soft runs on the frozen holdout.

Thresholds are chosen on validation only, one grid per label, maximizing F1.
The historical checkpoint and results/metrics.json are not opened for writing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from secondsight.data import index_images
from secondsight.evaluate import predict_network
from secondsight.labels import LABELS, load_annotations
from secondsight.metrics import score_predictions, tune_probability_thresholds
from secondsight.train import device_of

CHECKPOINTS = ROOT / "research" / "checkpoints"
OUT = ROOT / "research" / "results" / "controlled" / "hard_soft.json"


def apply_thresholds(probabilities: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    return np.stack(
        [probabilities[:, index] >= thresholds[label] for index, label in enumerate(LABELS)],
        axis=1,
    ).astype(np.int32)


def score_one(name: str, device) -> dict:
    path = CHECKPOINTS / f"{name}_seed0.pt"
    annotations = load_annotations(ROOT / "data" / "annotations")
    images = index_images(ROOT / "data" / "images")
    val_prob, val_target, _names = predict_network(path, annotations["val"], images, 32, device)
    thresholds = tune_probability_thresholds(val_prob, val_target)
    val_metrics = score_predictions(val_target, apply_thresholds(val_prob, thresholds))
    hold_prob, hold_target, _names = predict_network(path, annotations["holdout"], images, 32, device)
    hold_metrics = score_predictions(hold_target, apply_thresholds(hold_prob, thresholds))
    return {
        "checkpoint": str(path.relative_to(ROOT)),
        "thresholds_from": "validation F1, this model's scores only",
        "thresholds": thresholds,
        "validation": val_metrics,
        "holdout": hold_metrics,
        "holdout_images": int(len(hold_target)),
    }


def main() -> None:
    device = device_of()
    record = {
        "budget": "1 head epoch then 2 fine-tune epochs, seed 0, unweighted BCEWithLogitsLoss, frozen BatchNorm locked",
        "not_a_replacement_of": "checkpoints/secondsight.pt holdout macro F1 0.626",
        "device": str(device),
        "models": {name: score_one(name, device) for name in ("hard", "soft")},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
