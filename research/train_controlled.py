"""Hard versus soft labels. Saves only under research/checkpoints/.

The historical checkpoints are not loaded or overwritten. BatchNorm in frozen
blocks is locked. The budget here is shorter than the historical 3+7 epochs
and is identical for the two targets.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from secondsight.data import index_images
from secondsight.labels import FLAW_KEYS, LABELS, VOTE_THRESHOLD, load_annotations
from secondsight.model import build_model, freeze_backbone, lock_frozen_batchnorm, save_checkpoint, unfreeze_last_blocks
from secondsight.preprocess import imagenet_tensor, open_image
from secondsight.train import device_of

OUT = ROOT / "research" / "checkpoints"


class VoteDataset(Dataset):
    def __init__(self, rows, images, soft: bool, train: bool):
        self.rows = [row for row in rows if row["image"] in images]
        self.images = images
        self.soft = soft
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from torchvision.transforms.functional import hflip

        row = self.rows[index]
        image = open_image(self.images[row["image"]])
        tensor = imagenet_tensor(image)
        if self.train and torch.rand(1).item() < 0.5:
            tensor = hflip(tensor)
        if self.soft:
            target = torch.tensor([row[f"{label}_votes"] / 5 for label in LABELS], dtype=torch.float32)
        else:
            target = torch.tensor([float(row[label]) for label in LABELS], dtype=torch.float32)
        return tensor, target


def with_votes(rows, votes):
    enriched = []
    for row in rows:
        item = dict(row)
        item.update({f"{label}_votes": votes[row["image"]][label] for label in LABELS})
        enriched.append(item)
    return enriched


def run_epoch(model, loader, criterion, optimizer, device, train: bool) -> float:
    model.train(train)
    if train:
        lock_frozen_batchnorm(model)
    losses = []
    for batch, target in loader:
        batch = batch.to(device)
        target = target.to(device)
        with torch.set_grad_enabled(train):
            loss = criterion(model(batch), target)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                lock_frozen_batchnorm(model)
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=("hard", "soft"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs-head", type=int, default=1)
    parser.add_argument("--epochs-finetune", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = device_of()
    annotations = load_annotations(ROOT / "data" / "annotations")
    images = index_images(ROOT / "data" / "images")
    import json as _json
    votes = {}
    for name in ("train.json", "val.json"):
        for record in _json.loads((ROOT / "data" / "annotations" / name).read_text()):
            if "flaws" in record:
                votes[record["image"]] = {label: int(record["flaws"][FLAW_KEYS[label]]) for label in LABELS}
    fit = VoteDataset(with_votes(annotations["fit"], votes), images, args.target == "soft", True)
    # Validation loss uses the same target type as training.
    val = VoteDataset(with_votes(annotations["val"], votes), images, args.target == "soft", False)
    train_loader = DataLoader(fit, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = build_model(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    history = []
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.target}_seed{args.seed}.pt"

    def stage(name, epochs, lr, prepare):
        prepare(model)
        lock_frozen_batchnorm(model)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        for epoch in range(1, epochs + 1):
            train_loss = run_epoch(model, train_loader, criterion, optimizer, device, True)
            val_loss = run_epoch(model, val_loader, criterion, None, device, False)
            history.append({"stage": name, "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            print(f"{args.target} {name} {epoch}: train {train_loss:.4f} val {val_loss:.4f}", flush=True)
            save_checkpoint(path, model, {label: 0.5 for label in LABELS}, f"{args.target}-{name}")

    stage("frozen", args.epochs_head, 1e-3, freeze_backbone)
    stage("finetuned", args.epochs_finetune, 1e-4, lambda net: unfreeze_last_blocks(net, 4))
    record = {
        "target": args.target,
        "seed": args.seed,
        "epochs_head": args.epochs_head,
        "epochs_finetune": args.epochs_finetune,
        "loss": "unweighted BCEWithLogitsLoss",
        "batchnorm": "frozen blocks locked",
        "historical_checkpoint_untouched": True,
        "history": history,
        "vote_threshold_constant": VOTE_THRESHOLD,
    }
    path.with_suffix(".json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
