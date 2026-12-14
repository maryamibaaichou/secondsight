"""Local camera assistant. Photos stay in this process unless you save them yourself."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from secondsight.baseline import load_thresholds, scores_from_features
from secondsight.preprocess import baseline_features
from secondsight.prompts import GENERIC_PROMPT, choose_prompt

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "secondsight.pt"
BASELINE_PATH = ROOT / "results" / "baseline_thresholds.json"
SAMPLES = {
    "Dark label": "dark.jpg",
    "Bright label": "bright.jpg",
    "Blurry label": "blurry.jpg",
    "Sharp label": "sharp.jpg",
    "Wrong side": "wrong_side.jpg",
}

SPEAK_JS = """
(text, enabled) => {
  if (!enabled || !text) return;
  const utter = new SpeechSynthesisUtterance(text);
  utter.rate = 0.95;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utter);
}
"""


def _neural_scores(image: Image.Image) -> tuple[dict[str, float], dict[str, float]] | None:
    if not CHECKPOINT.exists():
        return None
    import torch

    from secondsight.model import load_checkpoint
    from secondsight.preprocess import imagenet_tensor

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, checkpoint = load_checkpoint(CHECKPOINT, device)
    batch = imagenet_tensor(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.sigmoid(model(batch))[0].detach().cpu().numpy()
    labels = checkpoint.get("labels", ["dark", "bright", "blur"])
    scores = {label: float(probabilities[index]) for index, label in enumerate(labels)}
    thresholds = {label: float(checkpoint["thresholds"][label]) for label in scores}
    return scores, thresholds


def analyze(image, condition):
    if image is None:
        return "", {}, "no photo yet", ""
    photo = Image.fromarray(image).convert("RGB") if isinstance(image, np.ndarray) else image.convert("RGB")
    neural = _neural_scores(photo)
    if neural is not None:
        scores, thresholds = neural
        source = "MobileNetV3-Small"
    else:
        thresholds = {"dark": 1.0, "bright": 1.0, "blur": 1.0}
        scores = scores_from_features(baseline_features(photo), load_thresholds(BASELINE_PATH))
        source = "brightness and sharpness rules"
    _prompt_id, specific = choose_prompt(scores, thresholds)
    spoken = specific if condition == "Specific instruction" else GENERIC_PROMPT
    shown = {label: round(value, 3) for label, value in scores.items()}
    return spoken, shown, source, spoken


def load_sample(name: str):
    path = ROOT / "samples" / SAMPLES[name]
    if not path.exists():
        return None
    return np.asarray(Image.open(path).convert("RGB"))


def keep_photo(image):
    if image is None:
        return "There is no photo to keep."
    return "Kept this photo in the session. It was not written to disk."


def build() -> gr.Blocks:
    with gr.Blocks(title="SecondSight") as demo:
        gr.Markdown(
            """# SecondSight
            One spoken suggestion while the object is still in reach.
            The picture stays in this session. A sharp photo of the wrong side can still pass,
            because the detector does not know what you meant to photograph.
            The sample pictures are drawings of a fictional label, not VizWiz photos.
            Turn speech off if a screen reader is already reading the text box.
            """
        )
        with gr.Row():
            image = gr.Image(
                type="numpy",
                label="Photo",
                sources=["upload", "webcam", "clipboard"],
                format="png",
            )
            with gr.Column():
                condition = gr.Radio(
                    ["Specific instruction", "Generic retake"],
                    value="Specific instruction",
                    label="Wording. The detector stays the same.",
                )
                prompt = gr.Textbox(label="What you would hear", lines=3)
                scores = gr.JSON(label="Scores")
                source = gr.Textbox(label="Detector")
                status = gr.Textbox(label="Session", interactive=False)
                speak = gr.Checkbox(value=True, label="Speak the suggestion")
                with gr.Row():
                    replay = gr.Button("Replay")
                    keep = gr.Button("Keep photo")
                    retake = gr.Button("Retake")
        with gr.Row():
            sample_buttons = []
            for name in SAMPLES:
                sample_buttons.append((name, gr.Button(name)))
        check = gr.Button("Check this photo", variant="primary")
        outputs = [prompt, scores, source, prompt]

        def announce(event):
            return event.then(fn=None, inputs=[prompt, speak], js=SPEAK_JS)

        announce(check.click(analyze, inputs=[image, condition], outputs=outputs))
        announce(image.change(analyze, inputs=[image, condition], outputs=outputs))
        announce(condition.change(analyze, inputs=[image, condition], outputs=outputs))
        replay.click(fn=None, inputs=[prompt, speak], js=SPEAK_JS)
        keep.click(keep_photo, inputs=image, outputs=status)
        retake.click(lambda: None, outputs=image)
        for name, button in sample_buttons:
            button.click(lambda choice=name: load_sample(choice), outputs=image)
        gr.Markdown(
            f"The generic condition says only: “{GENERIC_PROMPT}” "
            "Scores stay on screen either way."
        )
    return demo


def _keep_local_traffic_off_the_proxy() -> None:
    import os

    for key in ("NO_PROXY", "no_proxy"):
        parts = [part.strip() for part in os.environ.get(key, "").split(",") if part.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in parts:
                parts.append(host)
        os.environ[key] = ",".join(parts)


if __name__ == "__main__":
    _keep_local_traffic_off_the_proxy()
    build().launch()
