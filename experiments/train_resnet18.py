"""Train ResNet-18 on the same SecondSight labels. Writes only under experiments/.

The historical MobileNet checkpoints are not loaded or overwritten.
ResNet-18 has no MobileNet feature list. The head stage trains only the
final linear layer. The fine-tune stage unfreezes layer4, the last residual
stage, which is the documented counterpart of the last MobileNet blocks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from secondsight.data import QualityDataset, index_images
from secondsight.labels import LABELS, load_annotations
from secondsight.metrics import score_predictions, tune_probability_thresholds
from secondsight.model import save_checkpoint
from secondsight.train import device_of, positive_weights, run_epoch


def build_resnet(pretrained: bool = True) -> nn.Module:
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(LABELS))
    return model


def freeze_for_head(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def unfreeze_layer4(model: nn.Module) -> None:
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def count_parameters(model: nn.Module) -> dict:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def latency_ms(model, device, samples: int = 200) -> dict:
    model.eval()
    batch = torch.zeros(1, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(8):
            model(batch)
            if device.type == "mps":
                torch.mps.synchronize()
        times = []
        for _ in range(samples):
            start = time.perf_counter()
            model(batch)
            if device.type == "mps":
                torch.mps.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    values = np.asarray(times)
    return {"median_ms": float(np.median(values)), "p95_ms": float(np.quantile(values, 0.95)), "samples": samples}


def predict_split(model, rows, images, batch_size: int, device):
    dataset = QualityDataset(rows, images, train=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    probabilities = []
    targets = []
    with torch.no_grad():
        for batch, target, _names in loader:
            probabilities.append(torch.sigmoid(model(batch.to(device))).cpu().numpy())
            targets.append(target.numpy())
    return np.concatenate(probabilities), np.concatenate(targets).astype(np.int32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs-head", type=int, default=3)
    parser.add_argument("--epochs-finetune", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = device_of()
    annotations = load_annotations(ROOT / "data" / "annotations")
    images = index_images(ROOT / "data" / "images")
    fit = QualityDataset(annotations["fit"], images, train=True)
    val = QualityDataset(annotations["val"], images, train=False)
    train_loader = DataLoader(fit, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = build_resnet(True).to(device)
    weights = positive_weights(annotations["fit"]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
    folder = ROOT / "experiments" / "checkpoints" / f"resnet18_seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    history = []
    best_f1 = -1.0

    def stage(name: str, epochs: int, learning_rate: float, prepare) -> None:
        nonlocal best_f1
        prepare(model)
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=learning_rate,
            weight_decay=1e-4,
        )
        counts = count_parameters(model)
        for epoch in range(1, epochs + 1):
            train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, True)
            val_metrics = run_epoch(model, val_loader, criterion, None, device, False)
            row = {
                "stage": name,
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                "val_macro_f1_at_0.5": val_metrics["macro_f1"],
                "trainable_parameters": counts["trainable"],
            }
            history.append(row)
            (folder / "history.json").write_text(json.dumps(history, indent=2))
            print(
                f"resnet18 {name} {epoch}: train {train_metrics['loss']:.4f} "
                f"val macro F1 {val_metrics['macro_f1']:.4f}",
                flush=True,
            )
            if val_metrics["macro_f1"] > best_f1:
                best_f1 = val_metrics["macro_f1"]
                save_checkpoint(folder / "best.pt", model, {label: 0.5 for label in LABELS}, name)

    print(f"device={device} fit={len(fit)} val={len(val)}", flush=True)
    stage("frozen", args.epochs_head, 1e-3, freeze_for_head)
    if (folder / "best.pt").exists():
        saved = torch.load(folder / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"])
    stage("finetuned", args.epochs_finetune, 1e-4, unfreeze_layer4)
    checkpoint = folder / "best.pt"
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved["state_dict"])
    val_probabilities, val_targets = predict_split(model, annotations["val"], images, args.batch_size, device)
    thresholds = tune_probability_thresholds(val_probabilities, val_targets)
    hold_probabilities, hold_targets = predict_split(model, annotations["holdout"], images, args.batch_size, device)
    prediction = np.stack(
        [hold_probabilities[:, index] >= thresholds[label] for index, label in enumerate(LABELS)],
        axis=1,
    ).astype(np.int32)
    metrics = score_predictions(hold_targets, prediction)
    model.eval()
    timing = latency_ms(model, device)
    record = {
        "seed": args.seed,
        "epochs_head": args.epochs_head,
        "epochs_finetune": args.epochs_finetune,
        "loss": "BCEWithLogitsLoss with pos_weight clipped to [1, 10], fit split only",
        "fine_tune_modules": "layer4 and fc",
        "input_size": 224,
        "best_validation_macro_f1_at_0.5": best_f1,
        "thresholds": thresholds,
        "holdout": metrics,
        "parameters": count_parameters(build_resnet(False)),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "latency": timing,
        "historical_checkpoint_untouched": True,
        "history": history,
    }
    (folder / "evaluation.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({"holdout_macro_f1": metrics["macro_f1"], "thresholds": thresholds, "latency": timing}, indent=2), flush=True)


if __name__ == "__main__":
    main()
