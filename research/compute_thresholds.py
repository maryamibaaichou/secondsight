"""Threshold and calibration comparisons. Cutoffs are chosen on validation only."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from secondsight.labels import LABELS
from secondsight.metrics import score_predictions, tune_probability_thresholds

PRED = ROOT / "research" / "predictions"
OUT = ROOT / "research" / "results" / "thresholds"
FIG = ROOT / "research" / "figures" / "thresholds"


def read(split: str) -> dict[str, np.ndarray]:
    path = PRED / f"finetuned_{split}.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    scores = np.array([[float(row[f"{label}_score"]) for label in LABELS] for row in rows], dtype=np.float64)
    targets = np.array([[int(row[f"{label}_target"]) for label in LABELS] for row in rows], dtype=np.int32)
    votes = np.array([[int(row[f"{label}_votes"]) for label in LABELS] for row in rows], dtype=np.float64)
    stored = {label: float(rows[0][f"{label}_threshold"]) for label in LABELS}
    return {"scores": scores, "targets": targets, "votes": votes, "stored_thresholds": stored}


def apply_thresholds(scores: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    return np.stack(
        [scores[:, index] >= thresholds[label] for index, label in enumerate(LABELS)],
        axis=1,
    ).astype(np.int32)


def precision_constrained(scores: np.ndarray, targets: np.ndarray, floor: float = 0.50) -> dict[str, float]:
    from sklearn.metrics import precision_recall_fscore_support

    grid = np.linspace(0.05, 0.95, 37)
    chosen = {}
    for index, label in enumerate(LABELS):
        best = None
        fallback = None
        for threshold in grid:
            prediction = (scores[:, index] >= threshold).astype(np.int32)
            precision, recall, f1, _ = precision_recall_fscore_support(
                targets[:, index], prediction, average="binary", zero_division=0
            )
            row = (float(recall), float(f1), float(threshold), float(precision))
            if precision >= floor and (best is None or row > best):
                best = row
            if fallback is None or (precision, f1, threshold) > (fallback[3], fallback[1], fallback[2]):
                fallback = row
        chosen[label] = best[2] if best is not None else fallback[2]
    return chosen


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-logits))


def logits_of(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def fit_temperature(scores: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    logits = logits_of(scores)
    temperatures = {}
    grid = np.linspace(0.5, 3.0, 26)
    for index, label in enumerate(LABELS):
        best_t = 1.0
        best_nll = float("inf")
        y = targets[:, index]
        for temperature in grid:
            probability = sigmoid(logits[:, index] / temperature)
            nll = -np.mean(y * np.log(probability + 1e-8) + (1 - y) * np.log(1 - probability + 1e-8))
            if nll < best_nll:
                best_nll = float(nll)
                best_t = float(temperature)
        temperatures[label] = best_t
    return temperatures


def apply_temperature(scores: np.ndarray, temperatures: dict[str, float]) -> np.ndarray:
    logits = logits_of(scores)
    return np.stack(
        [sigmoid(logits[:, index] / temperatures[label]) for index, label in enumerate(LABELS)],
        axis=1,
    )


def expected_calibration_error(scores: np.ndarray, targets: np.ndarray, bins: int = 15) -> dict:
    report = {}
    for index, label in enumerate(LABELS):
        probability = scores[:, index]
        truth = targets[:, index]
        edges = np.linspace(0, 1, bins + 1)
        error = 0.0
        total = len(truth)
        for start, stop in zip(edges[:-1], edges[1:]):
            mask = (probability >= start) & (probability < stop if stop < 1 else probability <= stop)
            if not np.any(mask):
                continue
            error += mask.mean() * abs(probability[mask].mean() - truth[mask].mean())
        report[label] = {
            "ece": float(error),
            "brier_binary": float(brier_score_loss(truth, probability)),
            "average_precision": float(average_precision_score(truth, probability)),
            "roc_auc": float(roc_auc_score(truth, probability)),
        }
    return report


def selective(scores: np.ndarray, targets: np.ndarray, thresholds: dict[str, float]) -> dict:
    """Abstain on a label when its score is within 0.10 below the cutoff.

    Risk is 1 - accuracy among labels that are not abstained. Coverage is the
    fraction of label decisions that are not abstained. The band is the same
    0.10 already used by the spoken rule. It is not refit on the holdout.
    """
    covered = 0
    correct = 0
    total = scores.shape[0] * scores.shape[1]
    for index, label in enumerate(LABELS):
        score = scores[:, index]
        truth = targets[:, index]
        cutoff = thresholds[label]
        abstain = (score >= cutoff - 0.10) & (score < cutoff)
        decide = ~abstain
        prediction = score >= cutoff
        covered += int(decide.sum())
        correct += int((prediction[decide] == truth[decide]).sum())
    return {
        "coverage": covered / total,
        "risk_among_decisions": 1 - (correct / covered if covered else 0),
        "abstention_rate": 1 - covered / total,
    }


def main() -> None:
    val = read("val")
    hold = read("holdout")
    stored = hold["stored_thresholds"]
    f1_thresholds = tune_probability_thresholds(val["scores"], val["targets"])
    constrained = precision_constrained(val["scores"], val["targets"])
    temperatures = fit_temperature(val["scores"], val["targets"])
    val_cal = apply_temperature(val["scores"], temperatures)
    hold_cal = apply_temperature(hold["scores"], temperatures)
    calibrated_thresholds = tune_probability_thresholds(val_cal, val["targets"])
    fixed = {label: 0.5 for label in LABELS}
    candidates = {
        "T1_fixed_0.5": fixed,
        "T2_validation_f1": f1_thresholds,
        "T2_thresholds_stored_in_checkpoint": stored,
        "T3_precision_at_least_0.50_then_max_recall": constrained,
        "T4_temperature_scaled_then_validation_f1": calibrated_thresholds,
    }
    compared = {}
    for name, thresholds in candidates.items():
        source = hold_cal if name.startswith("T4") else hold["scores"]
        metrics = score_predictions(hold["targets"], apply_thresholds(source, thresholds))
        compared[name] = {"thresholds": thresholds, "holdout": metrics}
    payload = {
        "temperatures_fit_on_validation": temperatures,
        "uncalibrated_holdout": expected_calibration_error(hold["scores"], hold["targets"]),
        "temperature_scaled_holdout": expected_calibration_error(hold_cal, hold["targets"]),
        "brier_against_vote_fraction": {
            label: float(np.mean((hold["scores"][:, index] - hold["votes"][:, index] / 5) ** 2))
            for index, label in enumerate(LABELS)
        },
        "operating_points": {
            name: {
                "thresholds": value["thresholds"],
                "macro_f1": value["holdout"]["macro_f1"],
                "per_label_f1": {label: value["holdout"]["per_label"][label]["f1"] for label in LABELS},
                "per_label_precision": {label: value["holdout"]["per_label"][label]["precision"] for label in LABELS},
                "per_label_recall": {label: value["holdout"]["per_label"][label]["recall"] for label in LABELS},
            }
            for name, value in compared.items()
        },
        "T5_selective_on_stored_thresholds": selective(hold["scores"], hold["targets"], stored),
        "note": "Every cutoff above was chosen on the official validation split or fixed in advance. The holdout was only scored.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "thresholds.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps({name: value["macro_f1"] for name, value in payload["operating_points"].items()}, indent=2))


if __name__ == "__main__":
    main()
