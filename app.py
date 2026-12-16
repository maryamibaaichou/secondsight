"""Spoken camera assistant. The trained network is loaded once. Photos stay in memory."""

from __future__ import annotations

import argparse
import base64
import io
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from secondsight.prompts import GENERIC_PROMPT, PROMPTS, choose_prompt
from secondsight.speech import synthesize

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "secondsight.pt"

WELCOME = (
    "SecondSight. You do not have to look for a button. "
    "When I finish speaking, say take the photo. "
    "I will say if it is too dark, too bright, or blurry. "
    "Say take the photo again for another picture. "
    "You decide whether to keep the picture. "
    "The photo is sent to the computer running the model and is not saved. "
    "I cannot check what the object is, or whether writing can be read."
)
KEPT = "Kept this photo in this session. It was not saved as a file."
CLEARED = "Cleared. Take another photo when you are ready."
NO_PHOTO = "No photo arrived. Allow the camera, or upload a picture."
SCORED = "Playing the suggestion."
SCORED_QUIET = "The suggestion is written below. Speech is off."
VOICE_FAILED = "The spoken voice did not start. The words are written below."

WHY = {
    "dark": "Darkness is the only label at or above its threshold, so the dark sentence is used.",
    "bright": "Brightness is the only label at or above its threshold, so the bright sentence is used.",
    "blur": "Blur is the only label at or above its threshold, so the blur sentence is used.",
    "dark_and_blur": "Dark and blur are both at or above their thresholds. Exposure is spoken first.",
    "bright_and_blur": "Bright and blur are both at or above their thresholds. Exposure is spoken first.",
    "uncertain": "Nothing reached its threshold, and one score is within 0.10 below it, so the sentence stays unsure.",
    "none": "No label reached its threshold, so the clear-photo sentence is used.",
}

# A tiny silent clip, played inside the click, so the browser will allow the
# suggestion to play after the model answers. Each handler must stay a single
# function expression; a statement in front of it is discarded.
_UNLOCK_LINE = (
    'const primer = new Audio("data:audio/wav;base64,UklGRmQBAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YUABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==");\n'
    "  primer.play().catch(() => {});"
)

PAGE_JS = """
() => {
  if (window.__secondsightKeys) return;
  window.__secondsightKeys = true;
  const click = (id) => {
    const node = document.getElementById(id);
    const button = node && node.tagName === "BUTTON" ? node : node && node.querySelector("button");
    if (button) button.click();
  };
  document.addEventListener("keydown", (event) => {
    const tag = (event.target && event.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || event.metaKey || event.ctrlKey || event.altKey) return;
    const key = event.key.toLowerCase();
    if (key === "s") { event.preventDefault(); click("start-listen"); }
    if (key === "t") { event.preventDefault(); click("take-photo"); }
    if (key === "r") { event.preventDefault(); click("replay"); }
    if (key === "k") { event.preventDefault(); click("keep"); }
    if (key === "n") { event.preventDefault(); click("retake"); }
  });
  const showStatus = (text) => {
    const box = document.querySelector("#camera-status textarea");
    if (box) box.value = text;
  };
  const wantsPhoto = (text) => {
    const said = (text || "").toLowerCase().replace(/[^a-z\\s]/g, " ").replace(/\\s+/g, " ").trim();
    if (!said || said.length > 48) return false;
    return /^(please |ok |okay )?(take|snap)( the| a| my)? (photo|picture|pic)( please| now)?$/.test(said);
  };
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  window.__ssListenOn = false;
  window.__ssBusy = false;
  window.__ssHold = false;
  const openCamera = async () => {
    if (window.__ssVideo && window.__ssVideo.srcObject) return;
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 960 } }
    });
    const video = document.createElement("video");
    video.playsInline = true;
    video.muted = true;
    video.setAttribute("playsinline", "");
    video.style.position = "fixed";
    video.style.left = "-9999px";
    video.srcObject = stream;
    document.body.appendChild(video);
    await video.play();
    window.__ssStream = stream;
    window.__ssVideo = video;
    window.__ssCameraError = "";
  };
  if (Recognition) {
    const rec = new Recognition();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = "en-US";
    const begin = () => { try { rec.start(); } catch (err) {} };
    rec.onresult = (event) => {
      let latest = "";
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        latest = event.results[i][0].transcript || latest;
      }
      if (!latest || window.__ssHold || window.__ssBusy) return;
      if (!wantsPhoto(latest)) {
        showStatus("Heard: " + latest + ". Say take the photo.");
        return;
      }
      window.__ssBusy = true;
      showStatus("Heard take the photo. Taking the picture.");
      click("take-photo");
    };
    rec.onerror = (event) => {
      const reason = event && event.error;
      if (!reason || reason === "aborted" || reason === "no-speech") return;
      showStatus("The microphone was blocked (" + reason + "). Use the Take a photo button.");
    };
    rec.onend = () => {
      if (window.__ssListenOn && !window.__ssBusy) begin();
    };
    window.__ssArm = async () => {
      window.__ssHold = true;
      window.__ssListenOn = true;
      window.__ssBusy = false;
      begin();
      try {
        await openCamera();
      } catch (err) {
        window.__ssCameraError = (err && err.name) || "camera";
      }
    };
    window.__ssPrimeMic = () => { if (window.__ssArm) window.__ssArm(); };
    window.__ssStartMic = () => {
      window.__ssListenOn = true;
      window.__ssBusy = false;
      window.__ssHold = false;
      begin();
      showStatus(window.__ssCameraError
        ? "Listening, but the camera was blocked. Allow camera access, or use Take a photo."
        : "Listening. Say take the photo.");
    };
    window.__ssStopMic = () => {
      window.__ssHold = true;
    };
  } else {
    window.__ssArm = async () => {};
    window.__ssPrimeMic = () => {};
    window.__ssStartMic = () => {
      showStatus("This browser cannot hear a command. Use the Take a photo button.");
    };
    window.__ssStopMic = () => {};
  }
  const start = document.getElementById("start-listen");
  const button = start && start.tagName === "BUTTON" ? start : start && start.querySelector("button");
  if (button) button.focus();
}
"""

PLAY_JS = """
(enabled) => {
  const speakText = (done) => {
    const box = document.querySelector("#sentence textarea");
    const text = box && box.value;
    if (!text || !window.speechSynthesis) { if (done) done(); return; }
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 0.95;
    utter.onend = () => { if (done) done(); };
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utter);
  };
  if (!enabled) {
    const box = document.querySelector("#sentence textarea");
    if (box) box.focus();
    return;
  }
  window.__ssHold = true;
  let tries = 0;
  let sawPause = false;
  const timer = setInterval(() => {
    tries += 1;
    const root = document.querySelector("#voice");
    const buttons = root ? [...root.querySelectorAll("button")] : [];
    const pause = buttons.find((button) => (button.getAttribute("aria-label") || "").indexOf("Pause") === 0);
    const play = buttons.find((button) => (button.getAttribute("aria-label") || "") === "Play");
    if (pause) sawPause = true;
    if (sawPause && !pause) {
      clearInterval(timer);
      if (window.__ssStartMic) window.__ssStartMic();
      return;
    }
    if (!sawPause && play && tries === 12) play.click();
    if (!sawPause && tries === 30) {
      clearInterval(timer);
      speakText(() => { if (window.__ssStartMic) window.__ssStartMic(); });
    }
    if (tries > 450) {
      clearInterval(timer);
      if (window.__ssStartMic) window.__ssStartMic();
    }
  }, 100);
}
"""

REPLAY_JS = """
(enabled) => {
  const box = document.querySelector("#sentence textarea");
  const text = box && box.value;
  if (!enabled) {
    if (box) box.focus();
    return;
  }
  const audio = document.querySelector("#voice audio");
  if (audio && audio.src) {
    audio.currentTime = 0;
    audio.play().catch(() => {});
    return;
  }
  const play = document.querySelector('#voice button[aria-label="Play"]');
  if (play) { play.click(); return; }
  if (text && window.speechSynthesis) {
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  }
}
"""

CAPTURE_JS = """
async (payload, wording, enabled) => {
  """ + _UNLOCK_LINE + """
  const fail = (message) => ["error:" + message, wording, enabled];
  const paint = async (video) => {
    if (!video.videoWidth) {
      await new Promise((resolve) => {
        const done = () => resolve();
        video.addEventListener("loadeddata", done, { once: true });
        setTimeout(done, 900);
      });
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
    const longest = Math.max(video.videoWidth || 640, video.videoHeight || 480);
    const scale = Math.min(1, 1600 / longest);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round((video.videoWidth || 640) * scale));
    canvas.height = Math.max(1, Math.round((video.videoHeight || 480) * scale));
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!blob) return "";
    return await new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.readAsDataURL(blob);
    });
  };
  const ready = window.__ssVideo && window.__ssVideo.srcObject && window.__ssVideo.readyState >= 2;
  if (ready) {
    try {
      await window.__ssVideo.play();
      const dataUrl = await paint(window.__ssVideo);
      if (dataUrl) return [dataUrl, wording, enabled];
    } catch (error) {}
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return fail("This browser has no camera. Upload a picture instead.");
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 960 } }
    });
  } catch (error) {
    return fail("The camera was blocked. Allow camera access, or upload a picture.");
  }
  const video = document.createElement("video");
  video.playsInline = true;
  video.muted = true;
  video.style.position = "fixed";
  video.style.left = "-9999px";
  video.srcObject = stream;
  document.body.appendChild(video);
  try {
    await video.play();
    const dataUrl = await paint(video);
    if (!dataUrl) return fail("The camera did not return a photo.");
    return [dataUrl, wording, enabled];
  } catch (error) {
    return fail("The camera did not return a photo. Upload a picture instead.");
  } finally {
    stream.getTracks().forEach((track) => track.stop());
    video.remove();
  }
}
"""

UNLOCK_JS = """
async (enabled) => {
  """ + _UNLOCK_LINE + """
  if (window.__ssArm) await window.__ssArm();
  return [enabled];
}
"""

MAC_UNLOCK_JS = """
(wording, enabled) => {
  """ + _UNLOCK_LINE + """
  return [wording, enabled];
}
"""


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


def photo_from_payload(image) -> Image.Image | None:
    """Accept a browser data URL, a Gradio array, or a PIL image."""
    if image is None:
        return None
    if isinstance(image, str):
        if image == "":
            return None
        if not image.startswith("data:image") or len(image) > 12_000_000:
            return None
        _, encoded = image.split(",", 1)
        try:
            raw = base64.b64decode(encoded, validate=False)
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            return None
    if isinstance(image, np.ndarray):
        array = image
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        if array.ndim == 2:
            return Image.fromarray(array, mode="L").convert("RGB")
        return Image.fromarray(array[..., :3]).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return None


def _ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    fallback = Path("/opt/homebrew/bin/ffmpeg")
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError("ffmpeg is not installed")


def _meter(score: float, threshold: float) -> str:
    state = "speaks" if score >= threshold else "quiet"
    return f"{score:.3f}    threshold {threshold:.3f}    {state}"


def _voice(enabled: bool, text: str):
    if not enabled or not text.strip():
        return None
    try:
        return synthesize(text)
    except Exception as exc:
        print(f"voice failed: {exc}", flush=True)
        return None


def _advice(detector: TrainedDetector, photo: Image.Image, condition: str):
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


def _heard(enabled: bool, spoken: str, why: str, dark: str, bright: str, blur: str, model_line: str):
    voice = _voice(enabled, spoken)
    status = SCORED if voice is not None else (VOICE_FAILED if enabled else SCORED_QUIET)
    return status, voice, spoken, why, dark, bright, blur, model_line


def _empty(detector: TrainedDetector, enabled: bool, message: str):
    return (
        message,
        _voice(enabled, message),
        message,
        "",
        "",
        "",
        "",
        detector.model_line,
    )


def capture_from_mac():
    """One settled frame from the built-in camera. The file is deleted once it is in memory."""
    try:
        ffmpeg = _ffmpeg()
    except FileNotFoundError:
        return None, "ffmpeg is not installed, so this Mac cannot capture a photo."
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
            return None, "The camera did not answer in time. Allow camera access, then try again."
        frames = sorted(Path(folder).glob("frame_*.jpg"))
        if completed.returncode != 0 or not frames:
            detail = (completed.stderr or "The camera did not return a photo.").strip().splitlines()
            return None, detail[-1][:300] if detail else "The camera did not return a photo."
        image = Image.open(frames[-1]).convert("RGB")
        image.load()
    return image, "Captured from this computer's camera. The photo stays in this session."


def _warm_voice() -> None:
    lines = [WELCOME, KEPT, CLEARED, NO_PHOTO, GENERIC_PROMPT, *PROMPTS.values()]
    for line in lines:
        try:
            synthesize(line)
        except Exception as exc:
            print(f"voice warmup stopped: {exc}", flush=True)
            return
    print("voice ready", flush=True)


def build(detector: TrainedDetector, *, allow_mac_camera: bool) -> gr.Blocks:
    dark_t = detector.thresholds["dark"]
    bright_t = detector.thresholds["bright"]
    blur_t = detector.thresholds["blur"]
    css = """
    #sentence textarea {
        font-size: 1.45rem;
        font-weight: 650;
        line-height: 1.45;
    }
    #start-listen, #take-photo {
        min-height: 4.6rem;
        font-size: 1.45rem;
        font-weight: 700;
    }
    #replay, #keep, #retake {
        min-height: 3.2rem;
        font-size: 1.12rem;
    }
    #voice { margin-top: 0.4rem; }
    """
    theme = gr.themes.Soft(primary_hue="purple", neutral_hue="slate")
    with gr.Blocks(title="SecondSight") as demo:
        gr.Markdown(
            f"""# SecondSight
            One spoken suggestion. You keep the decision.

            Press **Start and hear how to use this**. When the instructions finish, say **take the photo**.
            You do not have to look for the button. The suggestion is played out loud, and the same words are written underneath.
            A flaw was learned only when at least two of five workers marked it.
            Spoken when a score reaches dark **{dark_t:.3f}**, bright **{bright_t:.3f}**, or blur **{blur_t:.3f}**.
            """
        )
        start = gr.Button("Start and hear how to use this", variant="primary", elem_id="start-listen")
        speak = gr.Checkbox(
            value=True,
            label="Speak out loud. Turn this off when a screen reader is already reading the page, so the sentence is spoken once.",
        )
        take = gr.Button("Take a photo", variant="primary", elem_id="take-photo")
        payload = gr.Textbox(visible=False)
        image = gr.Image(
            type="numpy",
            label="Photograph. You can also upload a picture here.",
            sources=["webcam", "upload", "clipboard"],
            format="png",
            height=380,
            elem_id="photo",
            buttons=[],
            webcam_options=gr.WebcamOptions(
                mirror=False,
                constraints={"facingMode": {"ideal": "environment"}},
            ),
            alt_text="Your photograph. The suggestion is in Listen.",
        )
        voice = gr.Audio(label="Listen", autoplay=True, interactive=False, elem_id="voice")
        prompt = gr.Textbox(label="The same words, written down", lines=4, elem_id="sentence")
        with gr.Row():
            replay = gr.Button("Replay", elem_id="replay")
            keep = gr.Button("Keep photo", elem_id="keep")
            retake = gr.Button("Retake", elem_id="retake")
        status = gr.Textbox(
            label="Status",
            value="Start plays the instructions. Then say take the photo.",
            interactive=False,
            lines=2,
            elem_id="camera-status",
        )
        with gr.Accordion("Scores, for a sighted check", open=False):
            gr.Markdown(
                "These numbers are for the course demo. The photographer hears the sentence in Listen, not these scores. "
                "A sharp photo of the wrong side can still pass."
            )
            why = gr.Textbox(label="Why this sentence", lines=3)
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
            mac = None
            if allow_mac_camera:
                mac = gr.Button("Capture from this computer's camera")
                gr.Markdown(
                    "That button uses the camera on the computer running the model. "
                    "On a public link, use Take a photo so the picture comes from the visitor."
                )

        heard = [status, voice, prompt, why, dark, bright, blur, model_line]

        def welcome(enabled):
            voice_out = _voice(bool(enabled), WELCOME)
            note = SCORED if voice_out is not None else (VOICE_FAILED if enabled else SCORED_QUIET)
            return voice_out, WELCOME, note

        def from_browser(data_url, wording, enabled):
            if isinstance(data_url, str) and data_url.startswith("error:"):
                message = data_url.split(":", 1)[1][:300] or NO_PHOTO
                return (gr.skip(), *_empty(detector, bool(enabled), message))
            photo = photo_from_payload(data_url)
            if photo is None:
                return (gr.skip(), *_empty(detector, bool(enabled), NO_PHOTO))
            advice = _advice(detector, photo, wording)
            return (np.asarray(photo), *_heard(bool(enabled), *advice))

        def from_upload(photo_value, wording, enabled):
            photo = photo_from_payload(photo_value)
            if photo is None:
                return _empty(detector, bool(enabled), NO_PHOTO)
            return _heard(bool(enabled), *_advice(detector, photo, wording))

        def from_condition(photo_value, wording, enabled):
            photo = photo_from_payload(photo_value)
            if photo is None:
                return (gr.skip(),) * len(heard)
            return _heard(bool(enabled), *_advice(detector, photo, wording))

        def from_mac(wording, enabled):
            photo, camera = capture_from_mac()
            if photo is None:
                empty = _empty(detector, bool(enabled), camera)
                return (gr.skip(), *empty)
            advice = _advice(detector, photo, wording)
            heard_now = _heard(bool(enabled), *advice)
            return (np.asarray(photo), camera, *heard_now[1:])

        def keep_photo(photo_value):
            if photo_from_payload(photo_value) is None:
                return "There is no photo to keep."
            return KEPT

        def clear_photo(enabled):
            voice_out = _voice(bool(enabled), CLEARED)
            return (
                None,
                CLEARED,
                voice_out,
                CLEARED,
                "",
                "",
                "",
                "",
                detector.model_line,
            )

        def play_after(event):
            return event.then(fn=None, inputs=[speak], js=PLAY_JS)

        play_after(start.click(welcome, inputs=[speak], outputs=[voice, prompt, status], js=UNLOCK_JS))
        play_after(
            take.click(
                from_browser,
                inputs=[payload, condition, speak],
                outputs=[image, *heard],
                js=CAPTURE_JS,
            )
        )
        play_after(image.upload(from_upload, inputs=[image, condition, speak], outputs=heard))
        play_after(condition.change(from_condition, inputs=[image, condition, speak], outputs=heard))
        replay.click(fn=None, inputs=[speak], js=REPLAY_JS)
        keep.click(keep_photo, inputs=[image], outputs=[status]).then(
            fn=None,
            inputs=[status, speak],
            js="""
            (message, enabled) => {
              if (!message) return;
              if (!enabled) {
                const box = document.querySelector("#camera-status textarea");
                if (box) box.focus();
                return;
              }
              if (!window.speechSynthesis) return;
              const utter = new SpeechSynthesisUtterance(message);
              utter.rate = 0.95;
              window.speechSynthesis.cancel();
              window.speechSynthesis.speak(utter);
            }
            """,
        )
        play_after(
            retake.click(
                clear_photo,
                inputs=[speak],
                outputs=[image, status, voice, prompt, why, dark, bright, blur, model_line],
            )
        )
        if mac is not None:
            play_after(
                mac.click(
                    from_mac,
                    inputs=[condition, speak],
                    outputs=[image, status, voice, prompt, why, dark, bright, blur, model_line],
                    js=MAC_UNLOCK_JS,
                )
            )
        demo.load(fn=None, js=PAGE_JS)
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
    parser = argparse.ArgumentParser(description="Run the SecondSight spoken assistant.")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Ask Gradio for a public link. Take a photo uses the visitor's camera.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Hide this computer's camera so a tunnel in front of the page is safe for visitors.",
    )
    args = parser.parse_args()
    _keep_local_traffic_off_the_proxy()
    if not CHECKPOINT.exists():
        raise SystemExit(f"Trained checkpoint not found: {CHECKPOINT}")
    detector = TrainedDetector.open(CHECKPOINT)
    threading.Thread(target=_warm_voice, name="secondsight-voice", daemon=True).start()
    demo, theme, css = build(detector, allow_mac_camera=not (args.share or args.public))
    demo.launch(theme=theme, css=css, share=args.share, server_port=7860)


if __name__ == "__main__":
    main()
