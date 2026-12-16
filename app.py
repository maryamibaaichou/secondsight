"""Local camera assistant. The trained network is loaded once. Photos stay in memory."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from secondsight.prompts import GENERIC_PROMPT, choose_prompt

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "secondsight.pt"

SPEAK_JS = """
(text, enabled) => {
  if (!enabled || !text) return;
  const utter = new SpeechSynthesisUtterance(text);
  utter.rate = 0.95;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utter);
}
"""

WHY = {
    "dark": "Darkness is the only label at or above its threshold, so the dark sentence is used.",
    "bright": "Brightness is the only label at or above its threshold, so the bright sentence is used.",
    "blur": "Blur is the only label at or above its threshold, so the blur sentence is used.",
    "dark_and_blur": "Dark and blur are both at or above their thresholds. Exposure is spoken first.",
    "bright_and_blur": "Bright and blur are both at or above their thresholds. Exposure is spoken first.",
    "uncertain": "Nothing reached its threshold, and one score is within 0.10 below it, so the sentence stays unsure.",
    "none": "No label reached its threshold, so the clear-photo sentence is used.",
}


class TrainedDetector:
    """The fine-tuned MobileNetV3-Small checkpoint. There is no stand-in model."""

    def __init__(self, model, checkpoint, device):
        self.model = model
        self.checkpoint = checkpoint
        self.device = device
        self.labels = [str(label) for label in checkpoint["labels"]]
        self.thresholds = {label: float(checkpoint["thresholds"][label]) for label in self.labels}
        stage = str(checkpoint.get("stage", "finetuned"))
        self.model_line = (
            f"MobileNetV3-Small, {stage} on VizWiz. "
            "Three sigmoids. Thresholds were chosen on the validation split, not on this photo."
        )

    @classmethod
    def open(cls, path: Path) -> "TrainedDetector":
        import torch

        from secondsight.model import load_checkpoint

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model, checkpoint = load_checkpoint(path, device)
        return cls(model, checkpoint, device)

    def scores_for(self, photo: Image.Image) -> dict[str, float]:
        import torch

        from secondsight.preprocess import imagenet_tensor

        batch = imagenet_tensor(photo).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probabilities = torch.sigmoid(self.model(batch))[0].detach().cpu().numpy()
        return {label: float(probabilities[index]) for index, label in enumerate(self.labels)}


def _ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    fallback = Path("/opt/homebrew/bin/ffmpeg")
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError("ffmpeg is not installed")


def _as_photo(image) -> Image.Image | None:
    if image is None:
        return None
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    return image.convert("RGB")


def _meter(score: float, threshold: float) -> str:
    state = "speaks" if score >= threshold else "quiet"
    return f"{score:.3f}    threshold {threshold:.3f}    {state}"


def _read(detector: TrainedDetector, image, condition: str):
    photo = _as_photo(image)
    if photo is None:
        return "", "Take a photo, or drop a real photograph here.", "", "", "", detector.model_line
    scores = detector.scores_for(photo)
    prompt_id, specific = choose_prompt(scores, detector.thresholds)
    if condition == "Generic retake":
        spoken = GENERIC_PROMPT
        why = (
            "These scores are from the trained network. "
            "This condition ignores them and always uses the generic sentence."
        )
    elif (
        prompt_id in {"dark", "bright"}
        and scores["dark"] >= detector.thresholds["dark"]
        and scores["bright"] >= detector.thresholds["bright"]
    ):
        spoken = specific
        why = "Dark and bright both reached their thresholds. The higher score is the one spoken."
    elif prompt_id == "uncertain":
        spoken = specific
        close = any(
            detector.thresholds[label] - 0.10 <= scores[label] < detector.thresholds[label]
            for label in scores
        )
        why = (
            WHY["uncertain"]
            if close
            else "Nothing reached its threshold. A dark or bright score is at least 0.50, so the sentence stays unsure."
        )
    else:
        spoken = specific
        why = WHY[prompt_id]
    return (
        spoken,
        why,
        _meter(scores["dark"], detector.thresholds["dark"]),
        _meter(scores["bright"], detector.thresholds["bright"]),
        _meter(scores["blur"], detector.thresholds["blur"]),
        detector.model_line,
    )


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


def build(detector: TrainedDetector) -> gr.Blocks:
    dark_t = detector.thresholds["dark"]
    bright_t = detector.thresholds["bright"]
    blur_t = detector.thresholds["blur"]
    css = """
    #sentence textarea {
        font-size: 1.35rem;
        font-weight: 650;
        line-height: 1.45;
    }
    """
    theme = gr.themes.Soft(primary_hue="purple", neutral_hue="slate")
    with gr.Blocks(title="SecondSight") as demo:
        gr.Markdown(
            f"""# SecondSight
            One spoken suggestion while the object is still in reach. You keep the decision.

            This page runs the **fine-tuned MobileNetV3-Small** trained on VizWiz.
            A flaw was learned only when at least two of five workers marked it.
            A label speaks when its score reaches the validation threshold:
            dark **{dark_t:.3f}**, bright **{bright_t:.3f}**, blur **{blur_t:.3f}**.
            """
        )
        with gr.Row():
            with gr.Column(scale=5):
                take = gr.Button("Take a photo", variant="primary", size="lg")
                image = gr.Image(
                    type="numpy",
                    label="Photograph",
                    sources=["upload", "clipboard"],
                    format="png",
                    height=420,
                )
                status = gr.Textbox(
                    label="Camera",
                    value="Take a photo uses this Mac’s camera. Or drop a photograph you already have.",
                    interactive=False,
                    lines=2,
                )
            with gr.Column(scale=6):
                prompt = gr.Textbox(label="Say this", lines=3, elem_id="sentence")
                why = gr.Textbox(label="Why", lines=3)
                with gr.Row():
                    dark = gr.Textbox(label="Dark")
                    bright = gr.Textbox(label="Bright")
                    blur = gr.Textbox(label="Blur")
                model_line = gr.Textbox(label="Model", value=detector.model_line, interactive=False)
                condition = gr.Radio(
                    ["Specific instruction", "Generic retake"],
                    value="Specific instruction",
                    label="Experiment. The detector stays the same. Only the sentence changes.",
                )
                speak = gr.Checkbox(value=True, label="Speak the suggestion")
                with gr.Row():
                    replay = gr.Button("Replay")
                    keep = gr.Button("Keep photo")
                    retake = gr.Button("Retake")
        gr.Markdown(
            "A sharp photo of the wrong side can still pass. "
            "The network does not check framing, what the object is, or whether text is readable. "
            "Turn speech off if a screen reader is already reading the page."
        )

        reading = [prompt, why, dark, bright, blur, model_line]

        def take_photo(wording):
            photo, camera = capture_from_mac()
            if not isinstance(photo, np.ndarray):
                return (gr.skip(), camera, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
            return (photo, camera, *_read(detector, photo, wording))

        def read_existing(photo, wording):
            if photo is None:
                return ("", "Take a photo, or drop a real photograph here.", "", "", "", detector.model_line)
            return _read(detector, photo, wording)

        def announce(event):
            return event.then(fn=None, inputs=[prompt, speak], js=SPEAK_JS)

        announce(take.click(take_photo, inputs=[condition], outputs=[image, status, *reading]))
        announce(image.upload(read_existing, inputs=[image, condition], outputs=reading))
        announce(condition.change(read_existing, inputs=[image, condition], outputs=reading))
        replay.click(fn=None, inputs=[prompt, speak], js=SPEAK_JS)
        keep.click(keep_photo, inputs=image, outputs=status)
        retake.click(
            lambda: (None, "Ready for another photo.", "", "", "", "", "", detector.model_line),
            outputs=[image, status, *reading],
        )
    return demo, theme, css


def _keep_local_traffic_off_the_proxy() -> None:
    import os

    for key in ("NO_PROXY", "no_proxy"):
        parts = [part.strip() for part in os.environ.get(key, "").split(",") if part.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in parts:
                parts.append(host)
        os.environ[key] = ",".join(parts)


def main() -> None:
    _keep_local_traffic_off_the_proxy()
    if not CHECKPOINT.exists():
        raise SystemExit(f"Trained checkpoint not found: {CHECKPOINT}")
    detector = TrainedDetector.open(CHECKPOINT)
    demo, theme, css = build(detector)
    demo.launch(theme=theme, css=css)


if __name__ == "__main__":
    main()
