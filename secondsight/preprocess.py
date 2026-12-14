"""Image measurements and the MobileNet input canvas."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224
DARK_LEVEL = 40 / 255
BRIGHT_LEVEL = 220 / 255


def open_image(path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def luminance(image: Image.Image, max_side: int = 640) -> np.ndarray:
    preview = image.copy()
    preview.thumbnail((max_side, max_side))
    pixels = np.asarray(preview, dtype=np.float32) / 255.0
    return 0.299 * pixels[:, :, 0] + 0.587 * pixels[:, :, 1] + 0.114 * pixels[:, :, 2]


def laplacian_variance(gray: np.ndarray) -> float:
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    center = gray[1:-1, 1:-1]
    response = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * center
    )
    return float(response.var())


def baseline_features(image: Image.Image) -> dict[str, float]:
    gray = luminance(image)
    return {
        "dark_fraction": float((gray < DARK_LEVEL).mean()),
        "bright_fraction": float((gray > BRIGHT_LEVEL).mean()),
        "laplacian_variance": laplacian_variance(gray),
    }


def letterbox(image: Image.Image, size: int = INPUT_SIZE) -> Image.Image:
    """Fit the photo inside a square canvas without cropping the edges."""
    image = image.convert("RGB")
    scale = min(size / image.width, size / image.height)
    resized = image.resize(
        (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale)))),
        Image.Resampling.BILINEAR,
    )
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    left = (size - resized.width) // 2
    top = (size - resized.height) // 2
    canvas.paste(resized, (left, top))
    return canvas


def imagenet_tensor(image: Image.Image):
    import torch

    canvas = letterbox(image)
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = (array - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
        IMAGENET_STD, dtype=np.float32
    )
    return torch.from_numpy(array.transpose(2, 0, 1))
