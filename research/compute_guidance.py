"""Compare spoken-advice policies on cached scores. No retraining."""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from secondsight.labels import LABELS
from secondsight.prompts import choose_prompt

PRED = ROOT / "research" / "predictions" / "finetuned_holdout.csv"
VAL = ROOT / "research" / "predictions" / "finetuned_val.csv"
OUT = ROOT / "research" / "results" / "guidance"


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def scores_of(row: dict) -> dict[str, float]:
    return {label: float(row[f"{label}_score"]) for label in LABELS}


def thresholds_of(row: dict) -> dict[str, float]:
    return {label: float(row[f"{label}_threshold"]) for label in LABELS}


def supported(row: dict) -> set[str]:
    return {label for label in LABELS if int(row[f"{label}_votes"]) >= 2}


def fired(scores: dict, thresholds: dict) -> set[str]:
    return {label for label in LABELS if scores[label] >= thresholds[label]}


def exposure_action(prompt_id: str) -> str | None:
    return {"dark": "dark", "bright": "bright", "dark_and_blur": "dark", "bright_and_blur": "bright", "blur": "blur"}.get(prompt_id)


def blur_first(scores, thresholds) -> str:
    prompt_id, _ = choose_prompt(scores, thresholds)
    active = fired(scores, thresholds)
    if "blur" in active and active.intersection({"dark", "bright"}):
        return "blur"
    return exposure_action(prompt_id)


def abstain_if_close(scores, thresholds, gap: float = 0.05) -> str | None:
    """Pre-specified gap of 0.05. It was not tuned on the holdout."""
    active = sorted(fired(scores, thresholds), key=lambda label: scores[label], reverse=True)
    if len(active) >= 2 and scores[active[0]] - scores[active[1]] < gap:
        return None
    return exposure_action(choose_prompt(scores, thresholds)[0])


def highest_fired(scores, thresholds) -> str | None:
    active = fired(scores, thresholds)
    if not active:
        prompt_id, _ = choose_prompt(scores, thresholds)
        return exposure_action(prompt_id)
    return max(active, key=lambda label: scores[label])


def binomial_two_sided(k: int, n: int) -> float | None:
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def bootstrap_mean(deltas: list[float], seed: int = 2026, draws: int = 5000) -> dict | None:
    if not deltas:
        return None
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(draws))
    return {"n": n, "mean": sum(deltas) / n, "low": means[int(0.025 * draws)], "high": means[int(0.975 * draws) - 1]}


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def evaluate(rows: list[dict], chooser) -> dict:
    advice = 0
    supported_advice = 0
    missed = 0
    abstained = 0
    reference = 0
    unsupported = 0
    prompts = Counter()
    per = {label: Counter() for label in LABELS}
    for row in rows:
        scores = scores_of(row)
        thresholds = thresholds_of(row)
        action = chooser(scores, thresholds)
        truth = supported(row)
        if truth:
            reference += 1
        if action is None:
            abstained += 1
            if truth:
                missed += 1
            continue
        advice += 1
        ok = action in truth
        supported_advice += int(ok)
        unsupported += int(not ok)
        per[action]["issued"] += 1
        per[action]["supported"] += int(ok)
    n = len(rows)
    return {
        "images": n,
        "advice_coverage": advice / n,
        "supported_advice_rate": rate(supported_advice, advice),
        "unsupported_per_100": 100 * unsupported / n,
        "missed_warning_rate": rate(missed, reference),
        "abstention_rate": abstained / n,
        "per_instruction": {
            label: {
                "issued": per[label]["issued"],
                "supported": per[label]["supported"],
                "precision": rate(per[label]["supported"], per[label]["issued"]),
            }
            for label in LABELS
        },
    }


def simultaneous(rows: list[dict]) -> dict:
    both = only_exposure = only_blur = neither = 0
    deltas = []
    exp_correct = blur_correct = 0
    b_exp_only = c_blur_only = 0
    for row in rows:
        scores = scores_of(row)
        thresholds = thresholds_of(row)
        active = fired(scores, thresholds)
        if "blur" not in active or not active.intersection({"dark", "bright"}):
            continue
        truth = supported(row)
        exposure = exposure_action(choose_prompt(scores, thresholds)[0])
        blur_choice = "blur"
        exposure_ok = exposure in truth
        blur_ok = blur_choice in truth
        both += int(exposure_ok and blur_ok)
        only_exposure += int(exposure_ok and not blur_ok)
        only_blur += int(blur_ok and not exposure_ok)
        neither += int(not exposure_ok and not blur_ok)
        deltas.append(int(blur_ok) - int(exposure_ok))
        exp_correct += int(exposure_ok)
        blur_correct += int(blur_ok)
        b_exp_only += int(exposure_ok and not blur_ok)
        c_blur_only += int(blur_ok and not exposure_ok)
    discordant = b_exp_only + c_blur_only
    return {
        "simultaneous_alerts": len(deltas),
        "only_exposure_supported": only_exposure,
        "only_blur_supported": only_blur,
        "both_supported": both,
        "neither_supported": neither,
        "exposure_first_supported": exp_correct,
        "blur_first_supported": blur_correct,
        "paired_difference_blur_minus_exposure": bootstrap_mean(deltas),
        "mcnemar": {
            "exposure_only_correct": b_exp_only,
            "blur_only_correct": c_blur_only,
            "exact_two_sided_p": binomial_two_sided(min(b_exp_only, c_blur_only), discordant),
        },
    }


def boundary() -> dict:
    thresholds = {"dark": 0.9, "bright": 0.65, "blur": 0.375}
    examples = {
        "A": {"dark": 0.899, "bright": 0.010, "blur": 0.380},
        "B": {"dark": 0.901, "bright": 0.010, "blur": 0.380},
    }
    report = {}
    for name, scores in examples.items():
        prompt_id, sentence = choose_prompt(scores, thresholds)
        report[name] = {
            "scores": scores,
            "fired": sorted(fired(scores, thresholds)),
            "prompt_id": prompt_id,
            "sentence": sentence,
        }
    return report


def main() -> None:
    rows = read_rows(PRED)
    policies = {
        "P1_exposure_first": lambda scores, thresholds: exposure_action(choose_prompt(scores, thresholds)[0]),
        "P2_blur_first": blur_first,
        "P3_highest_fired_score": highest_fired,
        "P5_abstain_when_top_two_fired_scores_differ_by_under_0.05": abstain_if_close,
    }
    results = {name: evaluate(rows, chooser) for name, chooser in policies.items()}
    payload = {
        "source": str(PRED.relative_to(ROOT)),
        "images": len(rows),
        "policies": results,
        "exposure_versus_blur_when_both_fire": simultaneous(rows),
        "boundary_examples": boundary(),
        "note": (
            "Supported means at least two annotators marked the spoken issue. "
            "It does not mean the next photograph improved."
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "policies.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps({key: value["supported_advice_rate"] for key, value in results.items()}, indent=2))


if __name__ == "__main__":
    main()
