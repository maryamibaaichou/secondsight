# Repository audit

Date: 16 December 2026. Branch: `research-upgrade`. The historical files `checkpoints/`, `results/metrics.json`, and `app.py` were not overwritten by this audit.

## What the repository already does

SecondSight scores three VizWiz quality flaws, darkness (`DRK`), excessive brightness (`BRT`), and blur (`BLR`). A flaw is positive when at least two of five crowd workers marked it. The network is MobileNetV3-Small with three independent sigmoids, trained with weighted binary cross-entropy. The spoken rule in `secondsight/prompts.py` prefers an exposure sentence over blur, keeps the higher score when dark and bright both fire, and uses an unsure sentence when a score is within 0.10 of its cutoff or, after the latest change on this branch's parent, when a dark or bright score is at least 0.50 and still under its cutoff.

The application in `app.py` separates four outcomes:

1. A detected issue is a score at or above its stored threshold. The page shows that score as "speaks".
2. The selected instruction is one sentence from `choose_prompt`. It is not the set of all speaking labels.
3. An uncertain prediction uses the unsure sentence and does not name a flaw.
4. No supported issue uses the clear-photo sentence.

The generic experimental condition in the live app ignores the scores and always says "Please try taking the photo again." That is a different rule from the specific condition. The research mode under `research/human_study/` does not change the live app. It withholds the generic retake when the specific rule would not have spoken.

## Holdout

`labels.is_holdout` keeps 15 percent of official training filenames by a SHA-1 of the filename. Official `data/annotations/test.json` has 8,000 filenames and no flaw votes. The historical macro F1 values in `results/metrics.json` are on this filename holdout, not on an unseen official test set. Validation chose both the checkpoint, at a temporary threshold of 0.5, and the later per-label F1 thresholds. Validation F1 is therefore optimistic. The quoted number is the holdout.

## Batch normalization

`freeze_backbone` sets `requires_grad = False` on the feature extractor. `train.run_epoch` then calls `model.train(True)`. In train mode, BatchNorm updates `running_mean` and `running_var` even when its affine weights do not receive gradients. `tests/test_bn.py` checks both facts: the historical train mode moves a frozen BatchNorm buffer, and `lock_frozen_batchnorm` keeps it fixed. The historical checkpoints were trained without that lock. They were not retrained. New controlled runs are expected to call the lock. A difference between a locked rerun and `checkpoints/finetuned.pt` is therefore not a failed reproduction of the saved file.

## Other limits

- The positive weight uses the full fit annotation count. Horizontal flip is the only geometric augmentation. Blur and brightness are not augmented, because those edits would change the worker label.
- Letterboxing to 224 with black padding can change a darkness score. The baseline measures a longer side of at most 640 for that reason.
- Accuracy is a weak summary. Darkness is about 6 percent of the fit images, so a detector that never says dark is still right on about 94 percent of them.
- The live page scores the fine-tuned checkpoint only. It does not fall back to the pixel rules.
- No classroom pilot has been run. Annotation-supported advice is not evidence that the next photograph improved.
- VizWiz photographs are local and gitignored. This research directory does not copy them into figures that are meant to be committed.

## What this upgrade adds

Cached scores, guidance-policy counts, threshold and calibration comparisons, and the documents in this directory. Those outputs are written under `research/` and do not replace `results/metrics.json`.
