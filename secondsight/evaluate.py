"""Compare the baseline with the neural checkpoints on the frozen holdout."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from secondsight.baseline import (
    extract_table,
    load_thresholds,
    predict_baseline,
    save_thresholds,
    tune_baseline,
)
from secondsight.data import QualityDataset, index_images
from secondsight.labels import LABELS, load_annotations
from secondsight.metrics import score_predictions, tune_probability_thresholds
from secondsight.model import build_model, load_checkpoint
from secondsight.train import device_of


def predict_network(checkpoint: Path, rows: list[dict], images: dict, batch_size: int, device):
    dataset = QualityDataset(rows, images, train=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model, _stored = load_checkpoint(checkpoint, device)
    probabilities = []
    targets = []
    names = []
    with torch.no_grad():
        for batch, target, batch_names in loader:
            logits = model(batch.to(device))
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            targets.append(target.numpy())
            names.extend(batch_names)
    return np.concatenate(probabilities), np.concatenate(targets).astype(np.int32), names


def latency_ms(checkpoint: Path, rows: list[dict], images: dict, device, samples: int = 200) -> dict:
    dataset = QualityDataset(rows[:samples], images, train=False)
    model, _stored = load_checkpoint(checkpoint, device)
    warmup = min(8, len(dataset))
    with torch.no_grad():
        for index in range(warmup):
            batch = dataset[index][0].unsqueeze(0).to(device)
            model(batch)
            if device.type == "mps":
                torch.mps.synchronize()
        times = []
        for index in range(len(dataset)):
            batch = dataset[index][0].unsqueeze(0).to(device)
            start = time.perf_counter()
            model(batch)
            if device.type == "mps":
                torch.mps.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    values = np.asarray(times)
    return {
        "samples": int(len(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.quantile(values, 0.95)),
    }


def error_cases(names, probabilities, targets, thresholds) -> dict:
    prediction = np.stack(
        [probabilities[:, index] >= thresholds[label] for index, label in enumerate(LABELS)],
        axis=1,
    )
    false_positive = None
    false_negative = None
    for row in range(len(names)):
        for index, label in enumerate(LABELS):
            score = float(probabilities[row, index])
            if targets[row, index] == 0 and prediction[row, index] and (
                false_positive is None or score > false_positive["score"]
            ):
                false_positive = {"image": names[row], "label": label, "score": score, "kind": "false_alarm"}
            if targets[row, index] == 1 and not prediction[row, index] and (
                false_negative is None or score < false_negative["score"]
            ):
                false_negative = {"image": names[row], "label": label, "score": score, "kind": "missed_issue"}
    return {"false_alarm": false_positive, "missed_issue": false_negative}


def tex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
    )


def format_score(value: float) -> str:
    """Print a probability without rounding a near-zero miss to 0.00."""
    if value >= 0.005:
        return f"{value:.2f}"
    return f"{value:.5f}"


def tex_table(results: dict) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Frozen training holdout. Validation chose each checkpoint and the F1-maximizing threshold for each label.}",
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"Method & Dark F1 & Bright F1 & Blur F1 & Macro F1 \\",
        r"\hline",
    ]
    for name, metrics in results["methods"].items():
        per = metrics["per_label"]
        lines.append(
            f"{tex_escape(name)} & {per['dark']['f1']:.3f} & {per['bright']['f1']:.3f} & "
            f"{per['blur']['f1']:.3f} & {metrics['macro_f1']:.3f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    latency = results.get("latency") or {}
    if latency:
        lines.append(
            r"\paragraph{Latency.}"
            f" After warm-up, the network forward pass on a photo that was already a tensor on the device took a median of "
            f"{latency['median_ms']:.1f} ms and a 95th percentile of {latency['p95_ms']:.1f} ms "
            f"on {latency.get('samples', 0)} photos."
        )
    errors = results.get("errors") or {}
    alarm = errors.get("false_alarm")
    miss = errors.get("missed_issue")
    if alarm or miss:
        lines.append(r"\paragraph{Two mistakes.}")
        if alarm:
            lines.append(
                f" The strongest false alarm is {tex_escape(alarm['image'])}, "
                f"scored {format_score(alarm['score'])} for {alarm['label']} with no such vote."
            )
        if miss:
            lines.append(
                f" A missed issue is {tex_escape(miss['image'])}, "
                f"scored {format_score(miss['score'])} for {miss['label']} when the votes mark that flaw."
            )
    fine = (results.get("methods") or {}).get("MobileNetV3-Small, last blocks fine-tuned")
    rules = (results.get("methods") or {}).get("Brightness and sharpness rules")
    if fine and rules:
        lines.append(r"\paragraph{Precision and recall.} ")
        for label in ("dark", "bright", "blur"):
            network = fine["per_label"][label]
            rule = rules["per_label"][label]
            lines.append(
                f" {label.capitalize()}: the network precision/recall/F1 is "
                f"{network['precision']:.3f}/{network['recall']:.3f}/{network['f1']:.3f}, "
                f"against {rule['precision']:.3f}/{rule['recall']:.3f}/{rule['f1']:.3f} for the rules."
            )
    return "\n".join(lines)


def evaluate(args: argparse.Namespace) -> None:
    device = device_of()
    annotations = load_annotations(args.annotations)
    images = index_images(args.images)
    val_features, val_targets, _val_names = extract_table(annotations["val"], images)
    hold_features, hold_targets, hold_names = extract_table(annotations["holdout"], images)
    tuned = tune_baseline(val_features, val_targets)
    save_thresholds(Path(args.results) / "baseline_thresholds.json", tuned)
    baseline_prediction = predict_baseline(hold_features, tuned)
    methods = {"Brightness and sharpness rules": score_predictions(hold_targets, baseline_prediction)}

    catalog = [
        ("frozen.pt", "MobileNetV3-Small, frozen features"),
        ("finetuned.pt", "MobileNetV3-Small, last blocks fine-tuned"),
    ]
    selected = Path(args.checkpoints) / "secondsight.pt"
    errors = {}
    latency = {}
    thresholds = {}
    by_stage = {}
    for filename, label in catalog:
        path = Path(args.checkpoints) / filename
        if not path.exists():
            continue
        val_probabilities, val_network_targets, _names = predict_network(
            path, annotations["val"], images, args.batch_size, device
        )
        model_thresholds = tune_probability_thresholds(val_probabilities, val_network_targets)
        hold_probabilities, hold_network_targets, network_names = predict_network(
            path, annotations["holdout"], images, args.batch_size, device
        )
        prediction = np.stack(
            [
                hold_probabilities[:, index] >= model_thresholds[label_name]
                for index, label_name in enumerate(LABELS)
            ],
            axis=1,
        ).astype(np.int32)
        methods[label] = score_predictions(hold_network_targets, prediction)
        stored = torch.load(path, map_location="cpu", weights_only=False)
        by_stage[stored.get("stage", filename)] = (
            model_thresholds,
            error_cases(network_names, hold_probabilities, hold_network_targets, model_thresholds),
        )

    if selected.exists():
        stored = torch.load(selected, map_location="cpu", weights_only=False)
        stage = stored.get("stage", "finetuned")
        if stage in by_stage:
            thresholds, errors = by_stage[stage]
        else:
            val_probabilities, val_network_targets, _names = predict_network(
                selected, annotations["val"], images, args.batch_size, device
            )
            thresholds = tune_probability_thresholds(val_probabilities, val_network_targets)
            hold_probabilities, hold_network_targets, network_names = predict_network(
                selected, annotations["holdout"], images, args.batch_size, device
            )
            errors = error_cases(network_names, hold_probabilities, hold_network_targets, thresholds)
        latency = latency_ms(selected, annotations["holdout"], images, device)
        model = build_model(pretrained=False)
        model.load_state_dict(stored["state_dict"])
        from secondsight.model import save_checkpoint

        save_checkpoint(selected, model, thresholds, stage)

    payload = {
        "split": "frozen 15 percent of the official VizWiz training images",
        "holdout_images_scored": int(len(hold_names)),
        "methods": methods,
        "threshold_rule": "max validation F1",
        "neural_thresholds": thresholds,
        "baseline_thresholds": {key: tuned[key] for key in ("dark_fraction", "bright_fraction", "laplacian_variance")},
        "errors": errors,
        "latency": latency,
    }
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    (results / "metrics.json").write_text(json.dumps(payload, indent=2))
    (results / "results_auto.tex").write_text(tex_table(payload))
    print(json.dumps(methods, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
