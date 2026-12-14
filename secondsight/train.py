"""Fine-tune MobileNetV3-Small on dark, bright, and blur."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from secondsight.data import QualityDataset, index_images
from secondsight.labels import LABELS, load_annotations
from secondsight.metrics import score_predictions
from secondsight.model import (
    build_model,
    freeze_backbone,
    save_checkpoint,
    trainable_parameters,
    unfreeze_last_blocks,
)


def device_of() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def positive_weights(rows: list[dict]) -> torch.Tensor:
    totals = np.array([sum(row[label] for row in rows) for label in LABELS], dtype=np.float32)
    totals = np.maximum(totals, 1.0)
    negative = len(rows) - totals
    return torch.tensor(np.clip(negative / totals, 1.0, 10.0), dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer, device, train: bool) -> dict:
    model.train(train)
    losses = []
    probabilities = []
    targets = []
    for batch, target, _names in tqdm(loader, leave=False):
        batch = batch.to(device)
        target = target.to(device)
        with torch.set_grad_enabled(train):
            logits = model(batch)
            loss = criterion(logits, target)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
        probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
        targets.append(target.detach().cpu().numpy())
    stacked_probabilities = np.concatenate(probabilities)
    stacked_targets = np.concatenate(targets).astype(np.int32)
    prediction = (stacked_probabilities >= 0.5).astype(np.int32)
    metrics = score_predictions(stacked_targets, prediction)
    metrics["loss"] = float(np.mean(losses))
    return metrics


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = device_of()
    annotations = load_annotations(args.annotations)
    images = index_images(args.images)
    fit = QualityDataset(annotations["fit"], images, train=True)
    val = QualityDataset(annotations["val"], images, train=False)
    if len(fit) == 0 or len(val) == 0:
        raise FileNotFoundError(
            f"Found {len(fit)} training photos and {len(val)} validation photos. "
            "Unzip the VizWiz image archives into the images folder first."
        )
    print(f"device={device} fit={len(fit)} missing_fit={fit.missing} val={len(val)}")

    train_loader = DataLoader(fit, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = build_model(pretrained=True).to(device)
    weights = positive_weights(annotations["fit"]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
    history = []
    best_f1 = -1.0
    checkpoint_dir = Path(args.checkpoints)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def stage(name: str, epochs: int, learning_rate: float, prepare) -> None:
        nonlocal best_f1
        prepare(model)
        optimizer = torch.optim.AdamW(trainable_parameters(model), lr=learning_rate, weight_decay=1e-4)
        stage_best = -1.0
        for epoch in range(1, epochs + 1):
            train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, True)
            val_metrics = run_epoch(model, val_loader, criterion, None, device, False)
            row = {
                "stage": name,
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
            history.append(row)
            print(
                f"{name} {epoch}: train loss {train_metrics['loss']:.4f} "
                f"val macro F1 {val_metrics['macro_f1']:.4f}"
            )
            placeholder = {label: 0.5 for label in LABELS}
            if val_metrics["macro_f1"] > stage_best:
                stage_best = val_metrics["macro_f1"]
                save_checkpoint(checkpoint_dir / f"{name}.pt", model, placeholder, name)
            if val_metrics["macro_f1"] > best_f1:
                best_f1 = val_metrics["macro_f1"]
                save_checkpoint(checkpoint_dir / "secondsight.pt", model, placeholder, name)

    stage("frozen", args.epochs_head, args.lr_head, freeze_backbone)
    if (checkpoint_dir / "frozen.pt").exists():
        frozen = torch.load(checkpoint_dir / "frozen.pt", map_location=device, weights_only=False)
        model.load_state_dict(frozen["state_dict"])
    stage("finetuned", args.epochs_finetune, args.lr_finetune, lambda net: unfreeze_last_blocks(net, 4))
    Path(args.results).mkdir(parents=True, exist_ok=True)
    (Path(args.results) / "training_history.json").write_text(json.dumps(history, indent=2))
    print(f"best validation macro F1 at 0.5: {best_f1:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations"))
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-head", type=int, default=3)
    parser.add_argument("--epochs-finetune", type=int, default=7)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
