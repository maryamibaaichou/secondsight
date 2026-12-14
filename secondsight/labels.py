"""VizWiz quality labels used by SecondSight.

Chiu, Zhao, and Gurari counted a flaw only when at least two of five
crowd workers marked it. The first experiment keeps the three flaws that
map to a spoken action: underexposure (DRK), overexposure (BRT), and
blur (BLR).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

LABELS = ("dark", "bright", "blur")
FLAW_KEYS = {"dark": "DRK", "bright": "BRT", "blur": "BLR"}
VOTE_THRESHOLD = 2
HOLDOUT_PERCENT = 15


def is_holdout(image_name: str) -> bool:
    """Return True for a frozen 15 percent of the official training names.

    The official test file does not include flaw votes. This hash selects
    the reported holdout before any threshold or checkpoint is chosen.
    """
    digest = hashlib.sha1(image_name.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100 < HOLDOUT_PERCENT


def votes_to_targets(flaws: dict) -> dict[str, int]:
    return {
        label: int(int(flaws[key]) >= VOTE_THRESHOLD)
        for label, key in FLAW_KEYS.items()
    }


def load_split(path: Path) -> list[dict]:
    records = json.loads(Path(path).read_text())
    rows = []
    for record in records:
        if "flaws" not in record:
            continue
        row = {"image": record["image"]}
        row.update(votes_to_targets(record["flaws"]))
        rows.append(row)
    return rows


def load_annotations(annotation_dir: Path) -> dict[str, list[dict]]:
    annotation_dir = Path(annotation_dir)
    train = load_split(annotation_dir / "train.json")
    fit = [row for row in train if not is_holdout(row["image"])]
    holdout = [row for row in train if is_holdout(row["image"])]
    return {
        "fit": fit,
        "holdout": holdout,
        "val": load_split(annotation_dir / "val.json"),
    }
