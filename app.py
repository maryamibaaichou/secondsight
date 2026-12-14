"""Local camera assistant. Photos stay in this process unless you save them yourself."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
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
def _ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    fallback = Path("/opt/homebrew/bin/ffmpeg")
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError("ffmpeg is not installed")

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


def capture_from_mac():
    """One settled frame from the built-in camera. The file is deleted once it is in memory."""
    try:
        ffmpeg = _ffmpeg()
    except FileNotFoundError:
        return gr.skip(), "ffmpeg is not installed, so this Mac cannot capture a photo."
    with tempfile.TemporaryDirectory(prefix="secondsight-") as folder:
        pattern = str(Path(folder) / "frame_%02d.jpg")
        command = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "avfoundation",
            "-framerate",
            "30",
            "-pixel_format",
            "uyvy422",
            "-i",
            "0",
            "-frames:v",
            "12",
            pattern,
        ]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired:
            return gr.skip(), "The camera did not answer in time. Allow camera access, then try again."
        frames = sorted(Path(folder).glob("frame_*.jpg"))
        if completed.returncode != 0 or not frames:
            detail = (completed.stderr or "The camera did not return a photo.").strip().splitlines()
            return gr.skip(), detail[-1][:300] if detail else "The camera did not return a photo."
        image = np.asarray(Image.open(frames[-1]).convert("RGB"))
    return image, "Captured from the Mac camera. The photo stays in this session."


def keep_photo(image):
    if image is None:
        return "There is no photo to keep."
    return "Kept this photo in the session. It was not written to disk."


def build() -> gr.Blocks:
    with gr.Blocks(title="SecondSight") as demo:
        gr.Markdown(
            """# SecondSight
            One spoken suggestion while the object is still in reach.
            **Take a photo** uses this Mac’s camera. The picture stays in this session.
            A sharp photo of the wrong side can still pass, because the detector does not
            know what you meant to photograph.
            Turn speech off if a screen reader is already reading the text box.
            """
        )
        take = gr.Button("Take a photo", variant="primary")
        with gr.Row():
            image = gr.Image(
                type="numpy",
                label="Photo",
                sources=["webcam", "upload", "clipboard"],
                format="png",
                webcam_options=gr.WebcamOptions(mirror=False),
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
        check = gr.Button("Check this photo")
        outputs = [prompt, scores, source, prompt]

        def announce(event):
            return event.then(fn=None, inputs=[prompt, speak], js=SPEAK_JS)

        take.click(capture_from_mac, outputs=[image, status])
        announce(check.click(analyze, inputs=[image, condition], outputs=outputs))
        announce(image.change(analyze, inputs=[image, condition], outputs=outputs))
        announce(condition.change(analyze, inputs=[image, condition], outputs=outputs))
        replay.click(fn=None, inputs=[prompt, speak], js=SPEAK_JS)
        keep.click(keep_photo, inputs=image, outputs=status)
        retake.click(lambda: None, outputs=image)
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
