"""Draw fictional product labels so the demo can run before VizWiz is downloaded.

Colors are chosen so the default brightness and sharpness rules say:
dark, bright, blur, or no issue. A little grain stands in for camera noise,
which keeps a dark or bright label from also falling under the blur cutoff.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples"
CODE = "K7MQ"


def font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def card(code: str | None) -> Image.Image:
    image = Image.new("RGB", (640, 480), (118, 108, 96))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((70, 50, 570, 430), radius=18, fill=(168, 158, 146), outline=(60, 45, 30), width=6)
    ink = (20, 18, 16)
    draw.text((110, 80), "FICTIONAL TEA", fill=ink, font=font(36))
    if code:
        draw.text((150, 180), code, fill=ink, font=font(120))
        draw.text((110, 340), "Sample label. Not a real product.", fill=(50, 40, 30), font=font(22))
    else:
        draw.text((140, 200), "OTHER SIDE", fill=(50, 40, 30), font=font(64))
        draw.rectangle((140, 300, 500, 340), fill=(40, 40, 40))
    return image


def grain(image: Image.Image, sigma: float, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    array = np.asarray(image).astype(np.float32)
    array += rng.normal(0, sigma, size=array.shape)
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))


def save(name: str, image: Image.Image) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    image.save(OUT / name, quality=92)


def main() -> None:
    sharp = card(CODE)
    save("sharp.jpg", grain(sharp, 2.0, 1))
    save("wrong_side.jpg", grain(card(None), 2.0, 2))
    save("blurry.jpg", grain(sharp.filter(ImageFilter.GaussianBlur(radius=14)), 1.0, 3))
    dark = Image.eval(sharp, lambda pixel: int(pixel * 0.16))
    save("dark.jpg", grain(dark, 4.0, 4))
    lifted = np.clip(np.asarray(sharp).astype(np.float32) * 0.22 + 210, 0, 255).astype(np.uint8)
    save("bright.jpg", grain(Image.fromarray(lifted), 3.5, 5))
    print(f"wrote fictional samples in {OUT}")


if __name__ == "__main__":
    main()
