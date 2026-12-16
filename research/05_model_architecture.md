# Implemented architecture

Counted by `research/compute_architecture.py` on the module `build_model` actually constructs. Weights were not loaded for the count. The checkpoint files on disk are listed by size only.

## Input

A photograph is oriented with its EXIF tag in the training loader, letterboxed to 224 by 224 with black borders, and normalized with ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225). The tensor is 1 × 3 × 224 × 224. The baseline does not use this canvas.

## Head

MobileNetV3-Small, as implemented by torchvision, ends in a linear layer of 1,000 logits. That layer is replaced by a linear layer of 3 logits, in the order dark, bright, blur. The module returns logits. Sigmoid is applied outside the module, in evaluation and in the app. The three scores are not forced to sum to one.

## Parameters

| Stage | Trainable parameters | Frozen parameters |
| --- | ---: | ---: |
| Full network | 1,520,931 | 0 |
| Backbone frozen, head trained | 593,923 | 927,008 |
| Last four feature modules and the head | 1,330,411 | 190,520 |

`checkpoints/secondsight.pt`, `finetuned.pt`, and `frozen.pt` are the historical files. Their byte sizes are in `research/architecture.json`. They were not retrained here.

## FLOPs

`torch.utils.flop_counter.FlopCounterMode` reports 110,978,944 FLOPs for one 224-pixel image. That is the counter's own total, not a hand count of multiply-adds. A MAC count would use a different convention and is not substituted here.

## What the training math is, in this code

Convolution in the torchvision blocks is the usual sum of a kernel against a local patch. Depthwise convolution, inside the inverted residual, uses one filter per input channel. The pointwise layer mixes channels. Squeeze-and-excitation pools each channel and reweights it. Hard-swish and ReLU are the activations already inside MobileNetV3-Small; this project did not replace them.

The training loss is `BCEWithLogitsLoss` with a positive weight clipped to the range 1 to 10, equal to `(N - P) / P` on the fit split. The optimizer is AdamW with weight decay 0.0001. The head stage uses learning rate 0.001 for 3 epochs. The fine-tune stage uses 0.0001 for up to 7 epochs. The saved epoch is the one with the highest validation macro F1 at threshold 0.5, which was fine-tune epoch 6 at 0.580. Validation loss rose while that F1 was still the best, so the checkpoint is not the minimum-loss epoch.

A sigmoid turns each logit into a score. A label speaks when the score reaches a threshold chosen later by maximizing that label's validation F1. Those stored thresholds are dark 0.900, bright 0.650, and blur 0.375.

## BatchNorm

Freezing `requires_grad` does not freeze BatchNorm running statistics while the module is in train mode. `tests/test_bn.py` demonstrates the update and the lock. The historical checkpoint was trained without the lock.

## Layer table

`research/model_layers.csv` lists named submodules. It is generated from the object, not drawn by hand.
