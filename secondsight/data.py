"""Find local VizWiz files and serve them to the training loop."""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset

from secondsight.labels import LABELS
from secondsight.preprocess import imagenet_tensor, open_image


def index_images(image_root: Path) -> dict[str, Path]:
    root = Path(image_root)
    found = {}
    if not root.exists():
        return found
    for path in root.rglob("*"):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            found[path.name] = path
    return found


class QualityDataset(Dataset):
    def __init__(self, rows: list[dict], images: dict[str, Path], train: bool = False):
        self.rows = [row for row in rows if row["image"] in images]
        self.images = images
        self.train = train
        self.missing = len(rows) - len(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch
        from torchvision.transforms.functional import hflip

        row = self.rows[index]
        image = open_image(self.images[row["image"]])
        tensor = imagenet_tensor(image)
        if self.train and torch.rand(1).item() < 0.5:
            tensor = hflip(tensor)
        target = torch.tensor([row[label] for label in LABELS], dtype=torch.float32)
        return tensor, target, row["image"]
