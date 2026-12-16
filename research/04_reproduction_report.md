# Reproduction

Command: `python research/compute_predictions.py`, then a validation-only retune of the frozen head from the saved scores. Checkpoints were read and not rewritten. `results/metrics.json` was not rewritten.

Device: Apple MPS. Torch and the platform string are in `research/results/reproduction/summary.json`. Checkpoint SHA-256 values are in that file and in the prediction CSV.

## Holdout macro F1, 3,660 photographs

| Method | Historical file | This rerun | Difference |
| --- | ---: | ---: | ---: |
| Brightness and sharpness rules | 0.462386 | 0.462386 | 0 |
| Frozen MobileNetV3-Small, its own validation F1 thresholds | 0.581716 | 0.581716 | 0 |
| Fine-tuned MobileNetV3-Small | 0.626025 | 0.626025 | 0 |

The frozen rerun matches only when the frozen model gets thresholds chosen on validation from its own scores: dark 0.800, bright 0.775, blur 0.450. Applying the fine-tuned thresholds (0.900, 0.650, 0.375) to the frozen scores drops its macro F1 to 0.562. That drop is a threshold mismatch, not a different checkpoint.

## What was saved

`research/predictions/finetuned_holdout.csv`, `finetuned_val.csv`, `frozen_holdout.csv`, and `frozen_val.csv`. Each row has an anonymous id, the filename already published in the annotation JSON, vote counts, binary targets, recovered logits, sigmoid scores, the threshold used for that file, the predicted bits, and the exposure-first sentence. Logits are the inverse sigmoid of the stored probabilities, clipped at 1e-6 inside later calibration code.

The historical holdout is still a slice of the official training filenames. The official test file was not scored.
