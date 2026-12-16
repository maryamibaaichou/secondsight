"""Reproduce the holdout, bootstrap it, and write the figures.

Reads the saved MobileNet score files and the saved pixel-rule thresholds.
Does not write into checkpoints/ or results/.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_curve

from secondsight.baseline import extract_table, load_thresholds, predict_baseline
from secondsight.data import index_images
from secondsight.labels import LABELS, load_annotations
from secondsight.metrics import score_predictions, tune_probability_thresholds
from secondsight.prompts import choose_prompt

PREDICTIONS = ROOT / "research" / "predictions"
OUT = ROOT / "experiments"
FIGURES = OUT / "figures"
RESULTS = OUT / "results"
TARGETS = {
    "rules": 0.462,
    "frozen": 0.582,
    "finetuned": 0.626,
}
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 2026


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def matrix_from(rows: list[dict], score_key: str = "_score") -> tuple[np.ndarray, np.ndarray, list[str]]:
    names = [row["image"] for row in rows]
    scores = np.array([[float(row[f"{label}{score_key}"]) for label in LABELS] for row in rows], dtype=np.float64)
    targets = np.array([[int(float(row[f"{label}_target"])) for label in LABELS] for row in rows], dtype=np.int32)
    return scores, targets, names


def votes_from(rows: list[dict]) -> np.ndarray:
    return np.array([[int(float(row[f"{label}_votes"])) for label in LABELS] for row in rows], dtype=np.int32)


def apply_thresholds(scores: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    return np.stack(
        [scores[:, index] >= thresholds[label] for index, label in enumerate(LABELS)],
        axis=1,
    ).astype(np.int32)


def binary_counts(target: np.ndarray, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    true_positive = (target & prediction).sum(axis=1)
    false_positive = ((1 - target) & prediction).sum(axis=1)
    false_negative = (target & (1 - prediction)).sum(axis=1)
    return true_positive, false_positive, false_negative


def f1_from_counts(true_positive, false_positive, false_negative) -> np.ndarray:
    precision = true_positive / np.maximum(true_positive + false_positive, 1)
    recall = true_positive / np.maximum(true_positive + false_negative, 1)
    total = precision + recall
    score = np.zeros_like(total)
    np.divide(2 * precision * recall, total, out=score, where=total > 0)
    return score


def bootstrap(methods: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    names = list(methods)
    length = len(next(iter(methods.values()))[0])
    for target, _prediction in methods.values():
        if len(target) != length:
            raise RuntimeError("Bootstrap inputs are not aligned.")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, length, size=(BOOTSTRAP_DRAWS, length))
    stored = {}
    for name, (target, prediction) in methods.items():
        per_label = {}
        macro = []
        for index, label in enumerate(LABELS):
            drawn_target = target[:, index][indices]
            drawn_prediction = prediction[:, index][indices]
            true_positive, false_positive, false_negative = binary_counts(drawn_target, drawn_prediction)
            precision = true_positive / np.maximum(true_positive + false_positive, 1)
            recall = true_positive / np.maximum(true_positive + false_negative, 1)
            f1 = f1_from_counts(true_positive, false_positive, false_negative)
            per_label[label] = {
                "f1": _interval(f1),
                "precision": _interval(precision),
                "recall": _interval(recall),
                "_draws": {"f1": f1, "precision": precision, "recall": recall},
            }
            macro.append(f1)
        stored[name] = {"macro_f1": _interval(np.mean(macro, axis=0)), "per_label": per_label, "macro_draws": np.mean(macro, axis=0)}
    differences = {}
    per_label_differences = {}
    order = [("finetuned", "frozen"), ("finetuned", "rules"), ("frozen", "rules")]
    for left, right in order:
        key = f"{left}_minus_{right}"
        differences[key] = _interval(stored[left]["macro_draws"] - stored[right]["macro_draws"])
        per_label_differences[key] = {}
        for label in LABELS:
            per_label_differences[key][label] = {}
            for metric in ("f1", "precision", "recall"):
                delta = stored[left]["per_label"][label]["_draws"][metric] - stored[right]["per_label"][label]["_draws"][metric]
                per_label_differences[key][label][metric] = _interval(delta)
    for name in stored:
        del stored[name]["macro_draws"]
        for label in LABELS:
            del stored[name]["per_label"][label]["_draws"]
    return {
        "draws": BOOTSTRAP_DRAWS,
        "seed": BOOTSTRAP_SEED,
        "methods": stored,
        "macro_f1_differences": differences,
        "per_label_differences": per_label_differences,
    }


def _interval(values: np.ndarray) -> dict:
    low, high = np.quantile(values, [0.025, 0.975])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high)}


def exposure_label(prompt_id: str) -> str | None:
    return {
        "dark": "dark",
        "bright": "bright",
        "blur": "blur",
        "dark_and_blur": "dark",
        "bright_and_blur": "bright",
    }.get(prompt_id)


def policy_labels(scores: dict[str, float], thresholds: dict[str, float]) -> dict[str, str | None]:
    prompt_id, _text = choose_prompt(scores, thresholds)
    fired = {label for label in LABELS if scores[label] >= thresholds[label]}
    exposure = exposure_label(prompt_id)
    if "blur" in fired and fired.intersection({"dark", "bright"}):
        blur_first = "blur"
    else:
        blur_first = exposure
    if fired:
        highest = max(fired, key=lambda label: scores[label])
    else:
        highest = exposure
    return {"exposure_first": exposure, "blur_first": blur_first, "highest_score": highest}


def guidance(rows: list[dict], thresholds: dict[str, float]) -> dict:
    chosen = {name: [] for name in ("exposure_first", "blur_first", "highest_score")}
    supported = {name: 0 for name in chosen}
    issued = {name: 0 for name in chosen}
    disagree = 0
    uncertain = 0
    clear = 0
    for row in rows:
        scores = {label: float(row[f"{label}_score"]) for label in LABELS}
        votes = {label: int(float(row[f"{label}_votes"])) for label in LABELS}
        prompt_id, _text = choose_prompt(scores, thresholds)
        if prompt_id == "uncertain":
            uncertain += 1
        if prompt_id == "none":
            clear += 1
        labels = policy_labels(scores, thresholds)
        named = [labels[name] for name in chosen]
        if len(set(named)) > 1:
            disagree += 1
        for name, label in labels.items():
            chosen[name].append(label)
            if label is None:
                continue
            issued[name] += 1
            if votes[label] >= 2:
                supported[name] += 1
    total = len(rows)
    summary = {}
    for name in chosen:
        summary[name] = {
            "coverage": issued[name] / total,
            "supported_when_issued": supported[name] / issued[name] if issued[name] else None,
            "issued": issued[name],
            "supported": supported[name],
        }
    summary["photos"] = total
    summary["policies_disagree"] = disagree
    summary["policies_disagree_rate"] = disagree / total
    summary["uncertain_rate"] = uncertain / total
    summary["clear_rate"] = clear / total
    summary["note"] = (
        "Support means at least two reviewers marked the flaw that was spoken. "
        "It is not a retake outcome and it is not a satisfaction score."
    )
    return summary


def write_metric_tables(summary: dict) -> None:
    metric_rows = []
    for method, block in summary["metrics"].items():
        metric_rows.append(
            {
                "method": method,
                "label": "macro",
                "precision": "",
                "recall": "",
                "f1": block["macro_f1"],
                "support": summary["holdout_images"],
            }
        )
        for label, stats in block["per_label"].items():
            metric_rows.append({"method": method, "label": label, **stats})
    save_table(RESULTS / "metrics.csv", metric_rows)
    boot_rows = []
    for method, block in summary["bootstrap"]["methods"].items():
        boot_rows.append({"comparison": method, "label": "macro", "metric": "f1", **block["macro_f1"]})
        for label, stats in block["per_label"].items():
            for metric, interval in stats.items():
                boot_rows.append({"comparison": method, "label": label, "metric": metric, **interval})
    for name, interval in summary["bootstrap"]["macro_f1_differences"].items():
        boot_rows.append({"comparison": name, "label": "macro", "metric": "difference", **interval})
    for name, labels in summary["bootstrap"].get("per_label_differences", {}).items():
        for label, stats in labels.items():
            for metric, interval in stats.items():
                boot_rows.append({"comparison": name, "label": label, "metric": f"{metric}_difference", **interval})
    save_table(RESULTS / "bootstrap_intervals.csv", boot_rows)
    guide = summary["guidance"]
    guide_rows = []
    for name in ("exposure_first", "blur_first", "highest_score"):
        guide_rows.append({"policy": name, **guide[name]})
    guide_rows.append(
        {
            "policy": "policies_disagree",
            "coverage": guide["policies_disagree_rate"],
            "supported_when_issued": "",
            "issued": guide["policies_disagree"],
            "supported": "",
        }
    )
    guide_rows.append(
        {
            "policy": "uncertain",
            "coverage": guide["uncertain_rate"],
            "supported_when_issued": "",
            "issued": "",
            "supported": "",
        }
    )
    guide_rows.append(
        {
            "policy": "clear",
            "coverage": guide["clear_rate"],
            "supported_when_issued": "",
            "issued": "",
            "supported": "",
        }
    )
    save_table(RESULTS / "guidance.csv", guide_rows)


def save_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_training() -> None:
    history = json.loads((ROOT / "results" / "training_history.json").read_text())
    stages = []
    for row in history:
        stages.append(row)
    xs = list(range(1, len(stages) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(xs, [row["train_loss"] for row in stages], marker="o", label="Train")
    axes[0].plot(xs, [row["val_loss"] for row in stages], marker="o", label="Validation")
    axes[0].set_xlabel("Epoch in the saved run")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].set_title("Historical weighted MobileNet loss")
    axes[1].plot(xs, [row["val_macro_f1"] for row in stages], marker="o", color="#5b2a86")
    axes[1].set_xlabel("Epoch in the saved run")
    axes[1].set_ylabel("Validation macro F1 at 0.5")
    axes[1].set_title("Validation F1 used to keep the checkpoint")
    fig.tight_layout()
    fig.savefig(FIGURES / "training_curves.png", dpi=200)
    fig.savefig(FIGURES / "training_curves.pdf")
    plt.close(fig)


def plot_confusion(name: str, target: np.ndarray, prediction: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for index, label in enumerate(LABELS):
        matrix = confusion_matrix(target[:, index], prediction[:, index], labels=[0, 1])
        axes[index].imshow(matrix, cmap="Purples")
        axes[index].set_title(label)
        axes[index].set_xlabel("Predicted")
        axes[index].set_ylabel("Reviewer label")
        axes[index].set_xticks([0, 1], ["quiet", "speaks"])
        axes[index].set_yticks([0, 1], ["absent", "present"])
        for row in range(2):
            for column in range(2):
                axes[index].text(column, row, str(matrix[row, column]), ha="center", va="center")
    fig.suptitle(f"{name} holdout")
    fig.tight_layout()
    fig.savefig(FIGURES / f"confusion_{name}.png", dpi=200)
    fig.savefig(FIGURES / f"confusion_{name}.pdf")
    plt.close(fig)


def plot_pr(name: str, scores: np.ndarray, target: np.ndarray) -> None:
    fig, axis = plt.subplots(figsize=(6, 4))
    for index, label in enumerate(LABELS):
        precision, recall, _thresholds = precision_recall_curve(target[:, index], scores[:, index])
        axis.plot(recall, precision, label=label)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title(f"{name} precision-recall, holdout")
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / f"pr_{name}.png", dpi=200)
    fig.savefig(FIGURES / f"pr_{name}.pdf")
    plt.close(fig)


def plot_threshold_sensitivity(scores: np.ndarray, target: np.ndarray, chosen: dict[str, float]) -> None:
    grid = np.linspace(0.05, 0.95, 37)
    fig, axis = plt.subplots(figsize=(7, 4))
    for index, label in enumerate(LABELS):
        values = []
        for threshold in grid:
            prediction = (scores[:, index] >= threshold).astype(np.int32)
            values.append(_f1(target[:, index], prediction))
        axis.plot(grid, values, label=label)
        axis.axvline(chosen[label], linestyle="--", alpha=0.45)
    axis.set_xlabel("Threshold")
    axis.set_ylabel("Validation F1")
    axis.set_title("Fine-tuned validation threshold sensitivity")
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "threshold_sensitivity.png", dpi=200)
    fig.savefig(FIGURES / "threshold_sensitivity.pdf")
    plt.close(fig)


def _f1(target: np.ndarray, prediction: np.ndarray) -> float:
    true_positive = int(((target == 1) & (prediction == 1)).sum())
    false_positive = int(((target == 0) & (prediction == 1)).sum())
    false_negative = int(((target == 1) & (prediction == 0)).sum())
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def plot_comparison(point: dict, intervals: dict) -> None:
    labels = ["rules", "frozen", "finetuned"]
    means = [intervals[name]["macro_f1"]["mean"] for name in labels]
    lows = [means[index] - intervals[name]["macro_f1"]["low"] for index, name in enumerate(labels)]
    highs = [intervals[name]["macro_f1"]["high"] - means[index] for index, name in enumerate(labels)]
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.bar(labels, [point[name] for name in labels], color=["#9aa0a6", "#7e57c2", "#5b2a86"], zorder=2)
    axis.errorbar(labels, means, yerr=[lows, highs], fmt="none", ecolor="black", capsize=4, zorder=3)
    axis.set_ylabel("Holdout macro F1")
    axis.set_title("10,000 paired bootstrap intervals")
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison.png", dpi=200)
    fig.savefig(FIGURES / "model_comparison.pdf")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(6, 4))
    names = list(intervals["differences"])
    centers = [intervals["differences"][name]["mean"] for name in names]
    yerr = [
        [centers[index] - intervals["differences"][name]["low"] for index, name in enumerate(names)],
        [intervals["differences"][name]["high"] - centers[index] for index, name in enumerate(names)],
    ]
    axis.errorbar(centers, range(len(names)), xerr=yerr, fmt="o", color="#5b2a86", capsize=4)
    axis.axvline(0, color="gray", linewidth=1)
    axis.set_yticks(range(len(names)), names)
    axis.set_xlabel("Macro F1 difference")
    axis.set_title("Paired bootstrap differences")
    fig.tight_layout()
    fig.savefig(FIGURES / "bootstrap_differences.png", dpi=200)
    fig.savefig(FIGURES / "bootstrap_differences.pdf")
    plt.close(fig)


def example_sheet(rows: list[dict], images: dict[str, Path], prediction: np.ndarray, target: np.ndarray) -> list[dict]:
    chosen = []
    for index, label in enumerate(LABELS):
        for kind, mask in (
            ("correct_positive", (prediction[:, index] == 1) & (target[:, index] == 1)),
            ("false_positive", (prediction[:, index] == 1) & (target[:, index] == 0)),
            ("false_negative", (prediction[:, index] == 0) & (target[:, index] == 1)),
        ):
            hits = np.flatnonzero(mask)
            if len(hits) == 0:
                continue
            pick = int(hits[0])
            record = {
                "kind": kind,
                "label": label,
                "image": rows[pick]["image"],
                "score": float(rows[pick][f"{label}_score"]),
                "votes": int(float(rows[pick][f"{label}_votes"])),
                "target": int(target[pick, index]),
                "prediction": int(prediction[pick, index]),
            }
            chosen.append(record)
    folder = FIGURES / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    tiles = []
    for record in chosen:
        path = images.get(record["image"])
        if path is None:
            continue
        image = Image.open(path).convert("RGB")
        image.thumbnail((320, 320))
        tiles.append((record, image))
    if not tiles:
        return chosen
    columns = 3
    rows_n = int(np.ceil(len(tiles) / columns))
    sheet = Image.new("RGB", (columns * 320, rows_n * 360), "white")
    for position, (record, image) in enumerate(tiles):
        x = (position % columns) * 320
        y = (position // columns) * 360
        sheet.paste(image, (x + (320 - image.width) // 2, y + 8))
    sheet.save(folder / "holdout_examples.png")
    return chosen


def per_image_rows(method: str, names: list[str], votes: np.ndarray, target: np.ndarray, scores: np.ndarray, prediction: np.ndarray) -> list[dict]:
    rows = []
    for index, name in enumerate(names):
        item = {"image_id": name, "method": method}
        for label_index, label in enumerate(LABELS):
            item[f"{label}_votes"] = int(votes[index, label_index])
            item[f"{label}_target"] = int(target[index, label_index])
            item[f"{label}_score"] = float(scores[index, label_index])
            item[f"{label}_prediction"] = int(prediction[index, label_index])
        rows.append(item)
    return rows


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    finetuned_rows = read_csv(PREDICTIONS / "finetuned_holdout.csv")
    frozen_rows = read_csv(PREDICTIONS / "frozen_holdout.csv")
    finetuned_val = read_csv(PREDICTIONS / "finetuned_val.csv")
    frozen_val = read_csv(PREDICTIONS / "frozen_val.csv")
    by_image = {row["image"]: row for row in finetuned_rows}
    frozen_rows = [row for row in frozen_rows if row["image"] in by_image]
    frozen_rows.sort(key=lambda row: row["image"])
    finetuned_rows = [by_image[row["image"]] for row in frozen_rows]

    fine_scores, fine_target, names = matrix_from(finetuned_rows)
    frozen_scores, frozen_target, frozen_names = matrix_from(frozen_rows)
    if names != frozen_names or not np.array_equal(fine_target, frozen_target):
        raise RuntimeError("Frozen and fine-tuned holdout rows are not the same photographs.")
    votes = votes_from(finetuned_rows)
    fine_thresholds = {label: float(finetuned_rows[0][f"{label}_threshold"]) for label in LABELS}
    val_scores, val_target, _val_names = matrix_from(finetuned_val)
    frozen_val_scores, frozen_val_target, _names = matrix_from(frozen_val)
    frozen_thresholds = tune_probability_thresholds(frozen_val_scores, frozen_val_target)
    fine_prediction = apply_thresholds(fine_scores, fine_thresholds)
    frozen_prediction = apply_thresholds(frozen_scores, frozen_thresholds)
    fixed_prediction = apply_thresholds(fine_scores, {label: 0.5 for label in LABELS})

    print("scoring pixel rules on the holdout", flush=True)
    annotations = load_annotations(ROOT / "data" / "annotations")
    images = index_images(ROOT / "data" / "images")
    holdout_by_name = {row["image"]: row for row in annotations["holdout"]}
    ordered_holdout = [holdout_by_name[name] for name in names]
    features, rule_target, rule_names = extract_table(ordered_holdout, images)
    if rule_names != names:
        raise RuntimeError("Pixel-rule rows are not aligned with the network rows.")
    rule_thresholds = load_thresholds(ROOT / "results" / "baseline_thresholds.json")
    rule_prediction = predict_baseline(features, rule_thresholds)

    metrics = {
        "rules": score_predictions(rule_target, rule_prediction),
        "frozen": score_predictions(frozen_target, frozen_prediction),
        "finetuned": score_predictions(fine_target, fine_prediction),
        "finetuned_fixed_0.5": score_predictions(fine_target, fixed_prediction),
    }
    published = {}
    for name, expected in TARGETS.items():
        measured = metrics[name]["macro_f1"]
        published[name] = {
            "stated": expected,
            "measured": measured,
            "absolute_difference": abs(measured - expected),
            "matches_when_rounded_to_3_decimals": round(measured, 3) == expected,
        }
    point = {name: metrics[name]["macro_f1"] for name in TARGETS}
    print("bootstrapping", flush=True)
    intervals = bootstrap(
        {
            "rules": (rule_target, rule_prediction),
            "frozen": (frozen_target, frozen_prediction),
            "finetuned": (fine_target, fine_prediction),
        }
    )
    advice = guidance(finetuned_rows, fine_thresholds)
    combined = []
    combined.extend(per_image_rows("rules", names, votes, rule_target, features, rule_prediction))
    combined.extend(per_image_rows("frozen", names, votes, frozen_target, frozen_scores, frozen_prediction))
    combined.extend(per_image_rows("finetuned", names, votes, fine_target, fine_scores, fine_prediction))
    save_table(RESULTS / "holdout_predictions.csv", combined)

    plot_training()
    plot_confusion("finetuned", fine_target, fine_prediction)
    plot_confusion("frozen", frozen_target, frozen_prediction)
    plot_confusion("rules", rule_target, rule_prediction)
    plot_pr("finetuned", fine_scores, fine_target)
    plot_pr("frozen", frozen_scores, frozen_target)
    plot_threshold_sensitivity(val_scores, val_target, fine_thresholds)
    comparison_intervals = {
        name: intervals["methods"][name] for name in TARGETS
    }
    comparison_intervals["differences"] = intervals["macro_f1_differences"]
    plot_comparison(point, comparison_intervals)
    examples = example_sheet(finetuned_rows, images, fine_prediction, fine_target)

    summary = {
        "holdout_images": len(names),
        "thresholds": {
            "rules": {key: rule_thresholds[key] for key in ("dark_fraction", "bright_fraction", "laplacian_variance")},
            "frozen_validation_f1": frozen_thresholds,
            "finetuned_stored": fine_thresholds,
        },
        "metrics": metrics,
        "published_check": published,
        "bootstrap": {
            "draws": intervals["draws"],
            "seed": intervals["seed"],
            "methods": intervals["methods"],
            "macro_f1_differences": intervals["macro_f1_differences"],
            "per_label_differences": intervals["per_label_differences"],
        },
        "ablation_fixed_threshold": {
            "fixed_0.5_macro_f1": metrics["finetuned_fixed_0.5"]["macro_f1"],
            "validation_f1_thresholds_macro_f1": metrics["finetuned"]["macro_f1"],
            "same_fine_tuned_scores": True,
        },
        "guidance": advice,
        "examples": examples,
        "example_images": "experiments/figures/examples/ is local and is not committed, because the photographs are VizWiz images.",
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    write_metric_tables(summary)
    print(json.dumps(published, indent=2), flush=True)
    print(json.dumps(intervals["macro_f1_differences"], indent=2), flush=True)


if __name__ == "__main__":
    main()
