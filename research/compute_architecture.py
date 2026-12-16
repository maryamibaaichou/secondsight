"""Record the implemented MobileNetV3-Small head. No training."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn

from secondsight.model import build_model, freeze_backbone, unfreeze_last_blocks
from secondsight.preprocess import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE

OUT = ROOT / "research"


def count(module: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in module.parameters())
    trainable = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
    return total, trainable


def main() -> None:
    model = build_model(pretrained=False)
    total, _ = count(model)
    freeze_backbone(model)
    _, frozen_trainable = count(model)
    unfreeze_last_blocks(model, 4)
    _, finetune_trainable = count(model)
    layers = []
    for name, module in model.named_modules():
        if name == "":
            continue
        params = sum(parameter.numel() for parameter in module.parameters(recurse=False))
        if params == 0 and not isinstance(module, (nn.Conv2d, nn.Linear, nn.Hardswish, nn.ReLU, nn.AdaptiveAvgPool2d)):
            continue
        layers.append({
            "name": name,
            "type": type(module).__name__,
            "parameters_excluding_children": params,
        })
    try:
        from torch.utils.flop_counter import FlopCounterMode

        fresh = build_model(pretrained=False)
        fresh.eval()
        with FlopCounterMode(display=False) as counter:
            fresh(torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE))
        flops = counter.get_total_flops()
    except Exception as exc:  # noqa: BLE001
        flops = None
        flop_error = str(exc)
    else:
        flop_error = None
    payload = {
        "input": [1, 3, INPUT_SIZE, INPUT_SIZE],
        "imagenet_mean": IMAGENET_MEAN,
        "imagenet_std": IMAGENET_STD,
        "outputs": ["dark", "bright", "blur"],
        "activation_on_outputs": "sigmoid, applied outside the module",
        "total_parameters": total,
        "trainable_when_backbone_frozen": frozen_trainable,
        "trainable_when_last_four_blocks_unfrozen": finetune_trainable,
        "frozen_parameters_in_head_only_stage": total - frozen_trainable,
        "flops_one_image_torch_flop_counter": flops,
        "flop_counter_note": flop_error or "Torch FlopCounterMode total. MACs are not identical to this FLOP count; the tool's own convention is used.",
        "checkpoint_file_bytes": {
            name: (ROOT / "checkpoints" / name).stat().st_size
            for name in ("frozen.pt", "finetuned.pt", "secondsight.pt")
            if (ROOT / "checkpoints" / name).exists()
        },
    }
    (OUT / "architecture.json").write_text(json.dumps(payload, indent=2))
    with (OUT / "model_layers.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "type", "parameters_excluding_children"])
        writer.writeheader()
        writer.writerows(layers)
    print(json.dumps({key: payload[key] for key in ("total_parameters", "trainable_when_backbone_frozen", "trainable_when_last_four_blocks_unfrozen", "flops_one_image_torch_flop_counter")}, indent=2))


if __name__ == "__main__":
    main()
