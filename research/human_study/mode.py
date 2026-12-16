"""Experimental wording. Does not change the live Gradio app.

Both conditions use the same scores and the same eligibility rule.
A trial is eligible only when the specific policy names a flaw.
The generic sentence is used only on those trials. It is not spoken when
the specific policy would have said the photograph is clear or unsure.
"""

from __future__ import annotations

import csv
from pathlib import Path

from secondsight.prompts import GENERIC_PROMPT, choose_prompt

ELIGIBLE = {"dark", "bright", "blur", "dark_and_blur", "bright_and_blur"}


def feedback(scores: dict[str, float], thresholds: dict[str, float], condition: str) -> dict:
    prompt_id, specific = choose_prompt(scores, thresholds)
    eligible = prompt_id in ELIGIBLE
    if condition == "specific":
        sentence = specific
    elif condition == "generic":
        sentence = GENERIC_PROMPT if eligible else specific
    else:
        raise ValueError("condition must be 'specific' or 'generic'")
    return {"prompt_id": prompt_id, "eligible": eligible, "sentence": sentence, "condition": condition}


def empty_results(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "participant_id",
            "trial_id",
            "condition",
            "task_id",
            "eligible",
            "prompt_id",
            "sentence",
            "retake_seconds",
            "transcription_correct",
            "retake_missing",
            "notes",
        ])
