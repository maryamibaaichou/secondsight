"""Turn a sentence into audio the page can play.

The voice is the computer's own speech command: macOS ``say``, or espeak
where that is installed. The samples stay in memory. Nothing is written
into the repository.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np

_LOCK = threading.Lock()
_CACHE: dict[str, tuple[int, np.ndarray]] = {}


def _read_wav(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width != 2 or rate <= 0 or not frames:
        raise RuntimeError("The speech command did not return a playable recording.")
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels)[:, 0]
    if samples.size < 1000:
        raise RuntimeError("The speech command returned a recording that is too short.")
    return rate, np.ascontiguousarray(samples)


def _render_with(command: list[str], path: Path) -> tuple[int, np.ndarray] | None:
    completed = subprocess.run(command, capture_output=True, text=True, timeout=40)
    if completed.returncode != 0 or not path.exists() or path.stat().st_size <= 44:
        return None
    return _read_wav(path)


def _render(text: str) -> tuple[int, np.ndarray]:
    say = shutil.which("say") or "/usr/bin/say"
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    with tempfile.TemporaryDirectory(prefix="secondsight-voice-") as folder:
        path = Path(folder) / "line.wav"
        if Path(say).exists():
            voices = (["-v", "Samantha"], [])
            for voice in voices:
                command = [
                    say,
                    "-o",
                    str(path),
                    "--file-format=WAVE",
                    "--data-format=LEI16@22050",
                    "-r",
                    "165",
                    *voice,
                    text,
                ]
                rendered = _render_with(command, path)
                if rendered is not None:
                    return rendered
        if espeak:
            command = [espeak, "-w", str(path), "-s", "150", text]
            rendered = _render_with(command, path)
            if rendered is not None:
                return rendered
    raise RuntimeError("This computer has no speech command, so the page cannot make an audio file.")


def synthesize(text: str) -> tuple[int, np.ndarray]:
    """Return ``(sample_rate, samples)`` for one sentence."""
    spoken = " ".join(text.split())
    if not spoken:
        raise ValueError("There is nothing to speak.")
    if len(spoken) > 800:
        spoken = spoken[:800]
    with _LOCK:
        cached = _CACHE.get(spoken)
        if cached is not None:
            rate, samples = cached
            return rate, samples.copy()
        rendered = _render(spoken)
        _CACHE[spoken] = rendered
        return rendered[0], rendered[1].copy()
