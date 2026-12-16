# Model card: SecondSight MobileNetV3-Small

## What it scores

Three independent probabilities, in this order: `dark`, `bright`, `blur`. Each score is a sigmoid. Training uses binary cross-entropy with a positive weight capped at 10, because dark and bright photos are uncommon in VizWiz.

## What a positive label means

A VizWiz crowd flaw counts when at least two of five workers marked it. `dark` is DRK, `bright` is BRT, and `blur` is BLR. Framing, obstruction, rotation, and “none” are recorded in the source data and are not outputs of this model.

## Input

EXIF orientation is applied. The photo is letterboxed to 224×224 RGB with black padding, then normalized with ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. Edges are kept. Training may flip the canvas horizontally. Brightness, blur, and rotation are not augmented, because those changes would rewrite the labels.

## Checkpoint

`checkpoints/secondsight.pt` stores the weights, the label order, the validation-tuned thresholds, and the preprocessing constants. The app and the evaluation script both read that file, so the spoken decision uses the same scores as the report.

## Limits

The checkpoint was selected on the official VizWiz validation split by macro F1 at a temporary threshold of 0.5. The spoken thresholds then maximize validation F1 for each label. Validation numbers are optimistic. The number to quote is the frozen training holdout written by `python -m secondsight.evaluate`.

The model does not know what the photographer is trying to capture. It does not verify that text is readable. Images scored by the app stay in memory.
