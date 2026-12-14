"""Brightness fractions and Laplacian variance, tuned on validation photos."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from secondsight.labels import LABELS
from secondsight.preprocess import baseline_features, open_image

DEFAULT_THRESHOLDS = {
    "dark_fraction": 0.50,
    "bright_fraction": 0.20,
    "laplacian_variance": 0.001,
}


def extract_table(rows: list[dict], images: dict[str, Path]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    features = []
    targets = []
    names = []
    for row in rows:
        path = images.get(row["image"])
        if path is None:
            continue
        measured = baseline_features(open_image(path))
        features.append(
            [
                measured["dark_fraction"],
                measured["bright_fraction"],
                measured["laplacian_variance"],
            ]
        )
        targets.append([row[label] for label in LABELS])
        names.append(row["image"])
    if not features:
        raise FileNotFoundError("No images were found for the baseline. Download the VizWiz photos first.")
    return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.int32), names


def _best_f1(values: np.ndarray, target: np.ndarray, higher_is_positive: bool) -> tuple[float, float]:
    from sklearn.metrics import f1_score

    candidates = np.unique(np.quantile(values, np.linspace(0.02, 0.98, 49)))
    best_threshold = float(candidates[len(candidates) // 2])
    best_score = -1.0
    for threshold in candidates:
        prediction = values >= threshold if higher_is_positive else values <= threshold
        score = f1_score(target, prediction.astype(np.int32), zero_division=0)
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold, best_score


def tune_baseline(features: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    dark, dark_f1 = _best_f1(features[:, 0], targets[:, 0], True)
    bright, bright_f1 = _best_f1(features[:, 1], targets[:, 1], True)
    blur, blur_f1 = _best_f1(features[:, 2], targets[:, 2], False)
    return {
        "dark_fraction": dark,
        "bright_fraction": bright,
        "laplacian_variance": blur,
        "validation_f1": {"dark": dark_f1, "bright": bright_f1, "blur": blur_f1},
    }


def predict_baseline(features: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    dark = features[:, 0] >= thresholds["dark_fraction"]
    bright = features[:, 1] >= thresholds["bright_fraction"]
    blur = features[:, 2] <= thresholds["laplacian_variance"]
    return np.stack([dark, bright, blur], axis=1).astype(np.int32)


def save_thresholds(path: Path, thresholds: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = {key: value for key, value in thresholds.items() if key != "validation_f1"}
    stored["validation_f1"] = thresholds.get("validation_f1", {})
    path.write_text(json.dumps(stored, indent=2))


def scores_from_features(features: dict[str, float], thresholds: dict[str, float]) -> dict[str, float]:
    """Map measurements to scores where a larger value means the flaw is more likely."""
    dark = features["dark_fraction"] / max(thresholds["dark_fraction"], 1e-8)
    bright = features["bright_fraction"] / max(thresholds["bright_fraction"], 1e-8)
    blur = thresholds["laplacian_variance"] / max(features["laplacian_variance"], 1e-8)
    return {
        "dark": float(min(dark, 1.0)),
        "bright": float(min(bright, 1.0)),
        "blur": float(min(blur, 1.0)),
    }


def load_thresholds(path: Path) -> dict[str, float]:
    if not Path(path).exists():
        return dict(DEFAULT_THRESHOLDS)
    stored = json.loads(Path(path).read_text())
    return {
        "dark_fraction": float(stored["dark_fraction"]),
        "bright_fraction": float(stored["bright_fraction"]),
        "laplacian_variance": float(stored["laplacian_variance"]),
    }
