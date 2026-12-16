"""Score the saved checkpoints again. Does not overwrite checkpoints or results/."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from secondsight.baseline import extract_table, load_thresholds, predict_baseline
from secondsight.data import index_images
from secondsight.evaluate import predict_network
from secondsight.labels import FLAW_KEYS, LABELS, VOTE_THRESHOLD, is_holdout, load_annotations
from secondsight.metrics import score_predictions
from secondsight.prompts import choose_prompt
from secondsight.train import device_of

OUT = ROOT / "research" / "predictions"
HISTORICAL = {
    "Brightness and sharpness rules": 0.462386160086919,
    "MobileNetV3-Small, frozen features": 0.581716008631515,
    "MobileNetV3-Small, last blocks fine-tuned": 0.626024697820816,
}


def anon(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]


def vote_map(annotation_dir: Path) -> dict[str, dict]:
    import json as _json

    found = {}
    for filename in ("train.json", "val.json"):
        for record in _json.loads((annotation_dir / filename).read_text()):
            if "flaws" not in record:
                continue
            found[record["image"]] = {
                label: int(record["flaws"][key]) for label, key in FLAW_KEYS.items()
            }
    return found


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def network_rows(model_name, checkpoint, split_name, records, images, votes, thresholds, device) -> tuple[list[dict], dict]:
    probabilities, targets, names = predict_network(checkpoint, records, images, 32, device)
    stored = torch.load(checkpoint, map_location="cpu", weights_only=False)
    logits = np.log(np.clip(probabilities, 1e-8, 1 - 1e-8) / np.clip(1 - probabilities, 1e-8, 1))
    prediction = np.stack(
        [probabilities[:, index] >= thresholds[label] for index, label in enumerate(LABELS)],
        axis=1,
    ).astype(np.int32)
    metrics = score_predictions(targets, prediction)
    rows = []
    for row_index, name in enumerate(names):
        scores = {label: float(probabilities[row_index, index]) for index, label in enumerate(LABELS)}
        prompt_id, sentence = choose_prompt(scores, thresholds)
        vote = votes[name]
        rows.append({
            "anon_id": anon(name),
            "image": name,
            "split": split_name,
            "model": model_name,
            "checkpoint_sha256": file_sha256(checkpoint),
            **{f"{label}_votes": vote[label] for label in LABELS},
            **{f"{label}_target": int(vote[label] >= VOTE_THRESHOLD) for label in LABELS},
            **{f"{label}_logit": float(logits[row_index, index]) for index, label in enumerate(LABELS)},
            **{f"{label}_score": scores[label] for label in LABELS},
            **{f"{label}_threshold": thresholds[label] for label in LABELS},
            **{f"{label}_pred": int(prediction[row_index, index]) for index, label in enumerate(LABELS)},
            "prompt_id": prompt_id,
            "sentence": sentence,
            "selected_issue_supported": "",
        })
    return rows, metrics


def main() -> None:
    device = device_of()
    annotations = load_annotations(ROOT / "data" / "annotations")
    images = index_images(ROOT / "data" / "images")
    votes = vote_map(ROOT / "data" / "annotations")
    checkpoint_dir = ROOT / "checkpoints"
    finetuned = torch.load(checkpoint_dir / "secondsight.pt", map_location="cpu", weights_only=False)
    thresholds = {label: float(finetuned["thresholds"][label]) for label in LABELS}
    catalog = [
        ("frozen", checkpoint_dir / "frozen.pt", "MobileNetV3-Small, frozen features"),
        ("finetuned", checkpoint_dir / "finetuned.pt", "MobileNetV3-Small, last blocks fine-tuned"),
    ]
    summary = {
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "thresholds_from": "checkpoints/secondsight.pt",
        "thresholds": thresholds,
        "holdout_rule": "sha1 filename, not the official test set",
        "official_test_used": False,
        "methods": {},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for key, path, label in catalog:
        for split_name in ("val", "holdout"):
            rows, metrics = network_rows(
                label, path, split_name, annotations[split_name], images, votes, thresholds, device
            )
            write_rows(OUT / f"{key}_{split_name}.csv", rows)
            if split_name == "holdout":
                historical = HISTORICAL[label]
                summary["methods"][label] = {
                    "macro_f1": metrics["macro_f1"],
                    "historical_macro_f1": historical,
                    "absolute_difference": abs(metrics["macro_f1"] - historical),
                    "per_label": metrics["per_label"],
                    "checkpoint_sha256": file_sha256(path),
                    "images": len(rows),
                }
    features, targets, names = extract_table(annotations["holdout"], images)
    baseline_thresholds = load_thresholds(ROOT / "results" / "baseline_thresholds.json")
    prediction = predict_baseline(features, baseline_thresholds)
    metrics = score_predictions(targets, prediction)
    label = "Brightness and sharpness rules"
    summary["methods"][label] = {
        "macro_f1": metrics["macro_f1"],
        "historical_macro_f1": HISTORICAL[label],
        "absolute_difference": abs(metrics["macro_f1"] - HISTORICAL[label]),
        "per_label": metrics["per_label"],
        "images": int(len(names)),
    }
    (ROOT / "research" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "research" / "results" / "reproduction" / "summary.json").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "research" / "results" / "reproduction" / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: value["macro_f1"] for key, value in summary["methods"].items()}, indent=2))


if __name__ == "__main__":
    main()
