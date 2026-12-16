"""Turn three quality scores into one spoken instruction.

Exposure is spoken before blur. That order is a design choice, not a claim
that the network knows the cause of the blur.
"""

from __future__ import annotations

LABELS = ("dark", "bright", "blur")

PROMPTS = {
    "dark": "The picture looks dark. Try adding light.",
    "bright": "The picture looks too bright. Try moving away from direct light.",
    "blur": "The picture looks blurry. Pause and hold the camera steady.",
    "dark_and_blur": "Try adding light first, then take another photo.",
    "bright_and_blur": "Try moving away from direct light first, then take another photo.",
    "none": "I didn't detect blur or an exposure problem. You can keep the photo or try again.",
    "uncertain": "I'm unsure about this photo. You can keep it or retake it.",
}

GENERIC_PROMPT = "Please try taking the photo again."


def _in_doubt(score: float, threshold: float, margin: float) -> bool:
    """A score under the cutoff that should not be called a clear photo.

    The band of 0.10 is the near miss. Darkness and brightness cutoffs sit
    above one half, because those scores run high on photographs the workers
    did not mark. A score of at least 0.50 on such a label is the unsure
    sentence, not the clear-photo sentence.
    """
    if score >= threshold:
        return False
    if score >= threshold - margin:
        return True
    return threshold > 0.50 and score >= 0.50


def choose_prompt(
    scores: dict[str, float],
    thresholds: dict[str, float],
    margin: float = 0.10,
) -> tuple[str, str]:
    """Return a prompt id and the sentence a photographer would hear."""
    fired = {label: float(scores[label]) >= float(thresholds[label]) for label in LABELS}
    if fired["dark"] and fired["bright"]:
        if float(scores["dark"]) >= float(scores["bright"]):
            fired["bright"] = False
        else:
            fired["dark"] = False
    if fired["dark"] and fired["blur"]:
        return "dark_and_blur", PROMPTS["dark_and_blur"]
    if fired["bright"] and fired["blur"]:
        return "bright_and_blur", PROMPTS["bright_and_blur"]
    if fired["dark"]:
        return "dark", PROMPTS["dark"]
    if fired["bright"]:
        return "bright", PROMPTS["bright"]
    if fired["blur"]:
        return "blur", PROMPTS["blur"]
    near = any(
        _in_doubt(float(scores[label]), float(thresholds[label]), margin) for label in LABELS
    )
    if near:
        return "uncertain", PROMPTS["uncertain"]
    return "none", PROMPTS["none"]
