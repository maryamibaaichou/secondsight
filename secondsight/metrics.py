"""Precision, recall, and F1 for the three quality labels."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from secondsight.labels import LABELS


def score_predictions(target: np.ndarray, prediction: np.ndarray) -> dict:
    per_label = {}
    macro = []
    for index, label in enumerate(LABELS):
        label_precision, label_recall, label_f1, label_support = precision_recall_fscore_support(
            target[:, index],
            prediction[:, index],
            average="binary",
            zero_division=0,
            pos_label=1,
        )
        per_label[label] = {
            "precision": float(label_precision),
            "recall": float(label_recall),
            "f1": float(label_f1),
            "support": int(target[:, index].sum()),
        }
        macro.append(float(label_f1))
    return {"per_label": per_label, "macro_f1": float(np.mean(macro))}


def tune_probability_thresholds(probabilities: np.ndarray, target: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import f1_score

    thresholds = {}
    grid = np.linspace(0.05, 0.95, 37)
    for index, label in enumerate(LABELS):
        best_threshold = 0.5
        best_score = -1.0
        for threshold in grid:
            prediction = (probabilities[:, index] >= threshold).astype(np.int32)
            score = f1_score(target[:, index], prediction, zero_division=0)
            if score > best_score:
                best_score = float(score)
                best_threshold = float(threshold)
        thresholds[label] = best_threshold
    return thresholds
