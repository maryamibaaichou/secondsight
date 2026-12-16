"""Exploratory counts for VizWiz-QualityIssues. Writes tables, not photographs."""

from __future__ import annotations

import csv
import json
from collections import Counter
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image

from secondsight.data import index_images
from secondsight.labels import FLAW_KEYS, LABELS, VOTE_THRESHOLD, is_holdout

ANN = ROOT / "data" / "annotations"
OUT = ROOT / "research"
FIG = OUT / "figures" / "dataset"


def load_records(name: str) -> list[dict]:
    return json.loads((ANN / name).read_text())


def vote_row(record: dict) -> dict:
    flaws = record["flaws"]
    row = {"image": record["image"]}
    for label, key in FLAW_KEYS.items():
        votes = int(flaws[key])
        row[f"{label}_votes"] = votes
        row[label] = int(votes >= VOTE_THRESHOLD)
    return row


def cooccurrence(rows: list[dict]) -> dict:
    pair_names = (("dark", "blur"), ("bright", "blur"), ("dark", "bright"))
    both = {f"{a}_and_{b}": 0 for a, b in pair_names}
    any_two = 0
    all_three = 0
    none = 0
    for row in rows:
        flags = [row[label] for label in LABELS]
        if sum(flags) == 0:
            none += 1
        if sum(flags) >= 2:
            any_two += 1
        if sum(flags) == 3:
            all_three += 1
        for a, b in pair_names:
            if row[a] and row[b]:
                both[f"{a}_and_{b}"] += 1
    return {"none_of_three": none, "two_or_more": any_two, "all_three": all_three, **both}


def summarize(name: str, rows: list[dict], images: dict[str, Path]) -> dict:
    present = [row for row in rows if row["image"] in images]
    missing = len(rows) - len(present)
    counts = {label: int(sum(row[label] for row in rows)) for label in LABELS}
    votes = {label: Counter(row[f"{label}_votes"] for row in rows) for label in LABELS}
    disagreed = {
        label: int(sum(1 <= row[f"{label}_votes"] <= 4 for row in rows)) for label in LABELS
    }
    return {
        "split": name,
        "records": len(rows),
        "images_on_disk": len(present),
        "missing_images": missing,
        "positive_counts": counts,
        "positive_rate": {label: counts[label] / len(rows) if rows else None for label in LABELS},
        "vote_histogram": {label: {str(vote): votes[label][vote] for vote in range(6)} for label in LABELS},
        "disagreement_1_to_4_votes": disagreed,
        "cooccurrence_binary_two_of_five": cooccurrence(rows),
    }


def resolutions(rows: list[dict], images: dict[str, Path], limit: int | None = None) -> dict:
    widths = []
    heights = []
    aspects = []
    used = 0
    for row in rows:
        path = images.get(row["image"])
        if path is None:
            continue
        with Image.open(path) as image:
            width, height = image.size
        widths.append(width)
        heights.append(height)
        aspects.append(width / height if height else None)
        used += 1
        if limit is not None and used >= limit:
            break
    if not widths:
        return {"measured": 0}
    widths.sort()
    heights.sort()
    aspects.sort()

    def mid(values):
        return values[len(values) // 2]

    return {
        "measured": used,
        "width_min": widths[0],
        "width_median": mid(widths),
        "width_max": widths[-1],
        "height_min": heights[0],
        "height_median": mid(heights),
        "height_max": heights[-1],
        "aspect_min": aspects[0],
        "aspect_median": mid(aspects),
        "aspect_max": aspects[-1],
    }


def write_figures(stats: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    fit = next(item for item in stats["splits"] if item["split"] == "fit")
    labels = list(LABELS)
    positives = [fit["positive_counts"][label] for label in labels]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.bar(labels, positives, color="#3d2b6b")
    axis.set_ylabel("Photographs with at least two votes")
    axis.set_title("Fit split, two-of-five rule")
    figure.tight_layout()
    figure.savefig(FIG / "class_distribution.png", dpi=160)
    figure.savefig(FIG / "class_distribution.pdf")
    plt.close(figure)

    matrix = [
        [fit["records"], fit["cooccurrence_binary_two_of_five"]["dark_and_bright"], fit["cooccurrence_binary_two_of_five"]["dark_and_blur"]],
        [fit["cooccurrence_binary_two_of_five"]["dark_and_bright"], fit["records"], fit["cooccurrence_binary_two_of_five"]["bright_and_blur"]],
        [fit["cooccurrence_binary_two_of_five"]["dark_and_blur"], fit["cooccurrence_binary_two_of_five"]["bright_and_blur"], fit["records"]],
    ]
    # Diagonal is the split size, not the positive count. Replace with positive counts
    # and off-diagonal with co-occurrence so the heatmap is the joint counts.
    joint = [
        [fit["positive_counts"]["dark"], fit["cooccurrence_binary_two_of_five"]["dark_and_bright"], fit["cooccurrence_binary_two_of_five"]["dark_and_blur"]],
        [fit["cooccurrence_binary_two_of_five"]["dark_and_bright"], fit["positive_counts"]["bright"], fit["cooccurrence_binary_two_of_five"]["bright_and_blur"]],
        [fit["cooccurrence_binary_two_of_five"]["dark_and_blur"], fit["cooccurrence_binary_two_of_five"]["bright_and_blur"], fit["positive_counts"]["blur"]],
    ]
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    image = axis.imshow(joint, cmap="Purples")
    axis.set_xticks(range(3), labels)
    axis.set_yticks(range(3), labels)
    for i in range(3):
        for j in range(3):
            axis.text(j, i, str(joint[i][j]), ha="center", va="center", color="black")
    axis.set_title("Fit split co-occurrence, two-of-five")
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    figure.savefig(FIG / "cooccurrence.png", dpi=160)
    figure.savefig(FIG / "cooccurrence.pdf")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    width = 0.25
    for index, label in enumerate(labels):
        histogram = [fit["vote_histogram"][label][str(vote)] for vote in range(6)]
        axis.bar([vote + (index - 1) * width for vote in range(6)], histogram, width=width, label=label)
    axis.set_xlabel("Crowd votes out of five")
    axis.set_ylabel("Photographs")
    axis.set_title("Fit split vote counts")
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIG / "vote_distribution.png", dpi=160)
    figure.savefig(FIG / "vote_distribution.pdf")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4))
    axis.bar(labels, [fit["disagreement_1_to_4_votes"][label] for label in labels], color="#6b4c9a")
    axis.set_ylabel("Photographs with 1 to 4 votes")
    axis.set_title("Fit split, not unanimous")
    figure.tight_layout()
    figure.savefig(FIG / "disagreement.png", dpi=160)
    figure.savefig(FIG / "disagreement.pdf")
    plt.close(figure)
    del matrix


def main() -> None:
    images = index_images(ROOT / "data" / "images")
    train = [vote_row(record) for record in load_records("train.json") if "flaws" in record]
    val = [vote_row(record) for record in load_records("val.json") if "flaws" in record]
    test = load_records("test.json")
    fit = [row for row in train if not is_holdout(row["image"])]
    holdout = [row for row in train if is_holdout(row["image"])]
    names = {
        "official_train": train,
        "fit": fit,
        "historical_holdout": holdout,
        "official_val": val,
    }
    stats = {
        "annotators_per_flaw_count": 5,
        "positive_rule": "at least 2 of 5",
        "official_test_records": len(test),
        "official_test_has_flaw_votes": any("flaws" in record for record in test),
        "filename_overlap_train_val": len({row["image"] for row in train} & {row["image"] for row in val}),
        "duplicate_train_filenames": len(train) - len({row["image"] for row in train}),
        "duplicate_val_filenames": len(val) - len({row["image"] for row in val}),
        "splits": [summarize(name, rows, images) for name, rows in names.items()],
        "resolutions": {
            name: resolutions(rows, images) for name, rows in names.items()
        },
        "note": (
            "The historical holdout is 15 percent of official training filenames, "
            "chosen by SHA-1 before training. It is not an untouched official test set. "
            "Official test.json has filenames and no flaw votes."
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_statistics.json").write_text(json.dumps(stats, indent=2))
    with (OUT / "data_statistics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "records", "missing_images", "dark", "bright", "blur", "dark_and_blur", "bright_and_blur", "dark_and_bright"])
        for item in stats["splits"]:
            co = item["cooccurrence_binary_two_of_five"]
            writer.writerow([
                item["split"], item["records"], item["missing_images"],
                item["positive_counts"]["dark"], item["positive_counts"]["bright"], item["positive_counts"]["blur"],
                co["dark_and_blur"], co["bright_and_blur"], co["dark_and_bright"],
            ])
    manifest = {
        "rule": "historical holdout = sha1(filename) first 8 hex digits as int, modulo 100, less than 15",
        "official_test_labeled": False,
        "counts": {item["split"]: item["records"] for item in stats["splits"]},
    }
    (OUT / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    write_figures(stats)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
