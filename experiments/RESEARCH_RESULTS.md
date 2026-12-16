# SecondSight research results

These measurements were produced from the saved checkpoints and from new runs that write only under `experiments/` and `research/`. They do not replace `checkpoints/secondsight.pt`, `results/metrics.json`, `results/baseline_thresholds.json`, or `results/training_history.json`.

The holdout is the same 3,660-image split used for the published macro F1 numbers. A flaw is present when at least two of five VizWiz reviewers marked it. The model emits three independent sigmoid scores: dark, bright, and blur.

## Methodology

The official VizWiz test file has no flaw votes, so it is not the evaluation set. The holdout is a frozen 15 percent of the official training filenames: `int(sha1(filename)[:8], 16) % 100 < 15`. That rule was fixed before training and before threshold selection. The fit split is the rest of the official training file. The validation split is the official validation file.

| Split | Images | Dark | Bright | Blur |
| --- | ---: | ---: | ---: | ---: |
| Fit | 19,771 | 1,157 | 1,057 | 8,086 |
| Holdout | 3,660 | 210 | 191 | 1,466 |
| Validation | 7,750 | 476 | 476 | 3,279 |
| Official training file (fit + holdout) | 23,431 | 1,367 | 1,248 | 9,552 |

Filename overlap is 0 between fit and holdout, fit and validation, and holdout and validation. Every annotated filename in those three splits is present on disk (0 missing). The image index also contains files outside these three lists; those files were not scored.

Preprocessing for the networks is a 224-pixel letterbox with black padding, ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`. Horizontal flip is used only on the fit split. Pixel-rule features are computed at a maximum side of 640: the fraction of luminance below 40/255, the fraction above 220/255, and the variance of a 4-neighbour Laplacian. Blur fires when that variance is below its cutoff.

The historical training loss is `BCEWithLogitsLoss` with `pos_weight = clip((N - P) / P, 1, 10)` computed on the fit split only. The weights are dark 10, bright 10, and blur 1.445. The optimiser is AdamW with weight decay `1e-4`. The head stage uses learning rate `1e-3` for 3 epochs. The fine-tune stage uses learning rate `1e-4` for up to 7 epochs and unfreezes the last four MobileNet feature modules. Batch size is 32. Seed is 0. Each stage keeps the weights with the highest validation macro F1 at a fixed cutoff of 0.5. The kept fine-tune epoch is epoch 6 (validation macro F1 at 0.5 = 0.5795). After that selection, each label’s decision threshold is chosen on validation only, on the grid 0.05, 0.075, …, 0.95, to maximise that label’s F1. The holdout is not used to train or to choose thresholds.

The historical trainer sets frozen parameters to `requires_grad = False` and still calls `model.train(True)`, so BatchNorm running statistics on frozen layers can change. That is the procedure that produced `checkpoints/secondsight.pt`. A later trainer can lock those layers in eval mode. A locked run is a different recipe.

Stored fine-tuned thresholds, read from the checkpoint and from the prediction file: dark 0.900, bright 0.650, blur 0.375. Frozen thresholds retuned on the frozen model’s own validation scores: dark 0.800, bright 0.775, blur 0.450. Pixel-rule thresholds, from `results/baseline_thresholds.json`: dark fraction 0.6569, bright fraction 0.1981, Laplacian variance 0.002806.

## Hardware and software

- Machine: Apple M5, arm64, 16 GB memory, macOS 26.6.2.
- Python 3.12.6 in `secondsight/.venv`.
- torch 2.15.0, torchvision 0.29.2, numpy 2.5.5, pillow 13.0.0, scikit-learn 1.10.0, matplotlib 3.11.2, gradio 6.33.0.
- The ResNet-18 process and the earlier controlled MobileNet runs printed `device=mps`.

## Random seeds

- Historical MobileNet training: seed 0.
- Bootstrap: NumPy `default_rng(2026)`, 10,000 resamples.
- Short hard-label and soft-label runs: seed 0.
- ResNet-18: seed 0 was started. Seeds 1 and 2 were not started.

## Task 1 — Reproduction of the 3,660-image holdout

Scores for the two MobileNet checkpoints were read from `research/predictions/`. Frozen and fine-tuned rows were aligned on filename. Pixel rules were recomputed on those same 3,660 files with the saved rule thresholds. Frozen probabilities were thresholded with cutoffs retuned on `frozen_val.csv`. Fine-tuned probabilities used the stored cutoffs.

| Method | Measured macro F1 | Stated | Absolute difference | Matches at 3 decimals |
| --- | ---: | ---: | ---: | --- |
| Pixel rules | 0.462386 | 0.462 | 0.000386 | yes |
| Frozen MobileNetV3-Small | 0.581716 | 0.582 | 0.000284 | yes |
| Fine-tuned MobileNetV3-Small | 0.626025 | 0.626 | 0.000025 | yes |

The stated figures are the measured figures rounded to three decimals. The reproduction matches.

One earlier table does not match 0.582 if it is recomputed from the frozen CSV’s prediction columns. Those columns were written with the fine-tuned cutoffs 0.900 / 0.650 / 0.375. That combination scores macro F1 0.562322 on the same frozen probabilities. The frozen model’s own validation cutoffs, 0.800 / 0.775 / 0.450, recover 0.581716. This analysis uses the own-cutoff figure.

Per-label precision, recall, and F1 on the holdout:

| Method | Label | Precision | Recall | F1 | Support |
| --- | --- | ---: | ---: | ---: | ---: |
| Rules | Dark | 0.675 | 0.376 | 0.483 | 210 |
| Rules | Bright | 0.207 | 0.319 | 0.251 | 191 |
| Rules | Blur | 0.546 | 0.812 | 0.653 | 1,466 |
| Frozen | Dark | 0.644 | 0.543 | 0.589 | 210 |
| Frozen | Bright | 0.419 | 0.471 | 0.443 | 191 |
| Frozen | Blur | 0.667 | 0.765 | 0.713 | 1,466 |
| Fine-tuned | Dark | 0.672 | 0.576 | 0.621 | 210 |
| Fine-tuned | Bright | 0.473 | 0.555 | 0.511 | 191 |
| Fine-tuned | Blur | 0.704 | 0.795 | 0.747 | 1,466 |

`experiments/results/holdout_predictions.csv` has 3,660 rows for each method (10,980 scored rows). Each row has the image filename, the three reviewer vote counts, the three binary labels, the three scores, and the three predictions. For the pixel rules, the score columns are the raw features (dark fraction, bright fraction, Laplacian variance). For the networks, the score columns are probabilities.

## Task 2 — Paired bootstrap

Ten thousand resamples draw whole photographs with replacement. The same index matrix is applied to every method. Thresholds stay fixed at the validation-selected values above. Intervals are the 2.5 and 97.5 percentiles. The point estimate is the full-holdout score. The interval mean is the mean of the resampled scores, so it can differ in the third decimal.

Macro F1, point estimate and 95 percent interval:

| Method | Point | Bootstrap mean | 95 percent interval |
| --- | ---: | ---: | --- |
| Pixel rules | 0.462 | 0.462 | 0.434 to 0.491 |
| Frozen MobileNetV3-Small | 0.582 | 0.581 | 0.553 to 0.609 |
| Fine-tuned MobileNetV3-Small | 0.626 | 0.625 | 0.597 to 0.652 |

Paired macro F1 differences (left minus right):

| Comparison | Mean | 95 percent interval |
| --- | ---: | --- |
| Fine-tuned − frozen | 0.044 | 0.023 to 0.065 |
| Fine-tuned − rules | 0.163 | 0.134 to 0.193 |
| Frozen − rules | 0.119 | 0.091 to 0.148 |

All three macro-difference intervals exclude zero.

Per-label intervals for the fine-tuned model:

| Label | F1 | Precision | Recall |
| --- | --- | --- | --- |
| Dark | 0.561 to 0.673 | 0.602 to 0.740 | 0.508 to 0.643 |
| Bright | 0.451 to 0.568 | 0.408 to 0.540 | 0.484 to 0.626 |
| Blur | 0.729 to 0.764 | 0.681 to 0.725 | 0.775 to 0.816 |

Paired fine-tuned minus frozen differences:

| Label | F1 difference | Precision difference | Recall difference |
| --- | --- | --- | --- |
| Dark | −0.010 to 0.074 | −0.029 to 0.085 | −0.013 to 0.080 |
| Bright | 0.023 to 0.111 | 0.007 to 0.102 | 0.031 to 0.137 |
| Blur | 0.022 to 0.047 | 0.022 to 0.052 | 0.015 to 0.047 |

The dark intervals include zero. The bright and blur intervals exclude zero. The macro gain of fine-tuning over the frozen head is visible for bright and blur. It is not resolved for dark on this holdout.

The full per-label intervals for all three methods are in `experiments/results/bootstrap_intervals.csv` and `experiments/results/summary.json`.

## Task 3 — ResNet-18

Seed 0 is training with the historical budget: 3 head epochs at learning rate `1e-3`, then 7 fine-tune epochs at `1e-4`, batch size 32, the same weighted loss, the same letterbox, and the same validation-F1 threshold grid. Checkpoints are written only to `experiments/checkpoints/resnet18_seed0/`. The historical MobileNet file is not opened for writing.

Documented differences from MobileNetV3-Small:

- The backbone is torchvision ResNet-18 with ImageNet-1K V1 weights. The final linear layer is replaced by a 3-output layer.
- The head stage trains only that linear layer. The fine-tune stage unfreezes `layer4` and the final layer. ResNet-18 has no list of MobileNet feature modules, so “the last four modules” is not a setting that exists for this network.
- The checkpoint is the stage with the highest validation macro F1 at cutoff 0.5, matching the selection rule that produced `checkpoints/secondsight.pt`.
- Evaluation scores the ResNet weights directly. It does not pass the file through `load_checkpoint`, which always builds MobileNetV3-Small.
- The latency helper inside the training script times a zero tensor of shape `1×3×224×224` after the tensor is on the device. The published MobileNet latency (median 3.775 ms, 95th percentile 4.237 ms, 200 holdout tensors) times real photographs. Those two protocols are different. A matched real-photo timing is run after the ResNet file exists, and only that matched timing is compared with 3.775 ms.

Completed epoch at the time this section was first written:

- Head epoch 1: train loss 0.7256, validation macro F1 at 0.5 = 0.5021.

The holdout macro F1, per-label scores, parameter count, checkpoint size, and latency are written to `experiments/checkpoints/resnet18_seed0/evaluation.json` when the process exits. They are not filled in here until that file exists. Seeds 1 and 2 were not started. One 3+7 run takes on the order of an hour on this Mac while the assistant is also running, so two further seeds and three matched MobileNet retrainings were outside the time available for this pass.

MobileNetV3-Small, counted with `pretrained=False`: 1,520,931 parameters. The frozen head has 593,923 trainable parameters. Unfreezing the last four feature modules leaves 1,330,411 trainable parameters. `checkpoints/secondsight.pt` is 6,215,487 bytes. `checkpoints/frozen.pt` is 6,210,973 bytes.

## Task 4 — Ablations

### A. Weighted BCE and standard BCE

This comparison was not run under matched conditions. The published 0.626 model uses weighted BCE, 3 head epochs plus 7 fine-tune epochs, and unlocked BatchNorm running statistics. A separate seed-0 run uses unweighted BCE, 1 head epoch plus 2 fine-tune epochs, and locked BatchNorm. On that short recipe the holdout macro F1 is 0.641616 for hard labels (votes turned into 0/1) and 0.647315 for soft labels (the training target is votes/5). Thresholds for those two models were chosen on each model’s own validation scores. Hard cutoffs were dark 0.375, bright 0.225, blur 0.375. Soft cutoffs were dark 0.250, bright 0.175, blur 0.275.

Those two numbers describe the short recipe. They do not replace 0.626, and the gap between 0.626 and 0.642 is not an estimate of the effect of `pos_weight`. A matched weighted-versus-unweighted run at the 3+7 budget, with the same BatchNorm behaviour and three seeds, was not completed.

### B. Fixed 0.5 cutoffs and validation-chosen cutoffs

This comparison uses one set of fine-tuned probabilities. Only the cutoffs change.

| Cutoffs | Holdout macro F1 |
| --- | ---: |
| Fixed 0.5 / 0.5 / 0.5 | 0.568036 |
| Validation F1 maximum, 0.900 / 0.650 / 0.375 | 0.626025 |

At the fixed 0.5 cutoff, dark precision is 0.362 and dark recall is 0.729 (F1 0.483). At 0.900, dark precision is 0.672 and dark recall is 0.576 (F1 0.621). Blur changes little (F1 0.743 at 0.5, F1 0.747 at 0.375). The validation search is what holds dark precision up.

### C. Classifier-only training and fine-tuning the last four modules

The published protocol is one sequential seed, not three paired trainings from scratch. After 3 classifier-only epochs, the frozen checkpoint’s holdout macro F1 at its own validation cutoffs is 0.581716. After fine-tuning the last four feature modules, the kept checkpoint’s holdout macro F1 is 0.626025. The paired bootstrap interval for that difference is 0.023 to 0.065.

Validation macro F1 at cutoff 0.5 during that saved run:

| Stage | Epoch | Train loss | Validation loss | Validation macro F1 at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| Frozen head | 1 | 0.6989 | 0.6552 | 0.4809 |
| Frozen head | 2 | 0.6196 | 0.6408 | 0.4834 |
| Frozen head | 3 | 0.5876 | 0.6427 | 0.5065 |
| Last four modules | 1 | 0.5080 | 0.6036 | 0.5415 |
| Last four modules | 2 | 0.4398 | 0.6071 | 0.5585 |
| Last four modules | 3 | 0.3959 | 0.6326 | 0.5721 |
| Last four modules | 4 | 0.3539 | 0.6676 | 0.5734 |
| Last four modules | 5 | 0.3146 | 0.7355 | 0.5707 |
| Last four modules | 6 | 0.2874 | 0.7692 | 0.5795 |
| Last four modules | 7 | 0.2661 | 0.7989 | 0.5775 |

Training loss fell through the fine-tune while validation loss rose. Epoch 6 is the kept checkpoint. Three paired repeats of this comparison were not run.

## Task 5 — Spoken guidance on the saved fine-tuned predictions

The three policies read the same 3,660 fine-tuned scores and the stored cutoffs. Exposure-first is the policy in the assistant: a fired exposure flaw is spoken before blur, and the higher exposure score wins if dark and bright both fire. Blur-first speaks blur when blur and an exposure flaw both fire. Highest-score speaks the fired label with the largest probability. A policy issues no flaw name when nothing is at or above its cutoff.

“Supported” means at least two reviewers marked the flaw that was selected. It is agreement with the existing annotation. It is not evidence that a retake succeeded, and it is not a satisfaction score. No participant study was run.

| Policy | Photos with a named flaw | Coverage | Supported among those | Support rate |
| --- | ---: | ---: | ---: | ---: |
| Exposure-first | 1,773 | 0.484 | 1,186 | 0.669 |
| Blur-first | 1,773 | 0.484 | 1,237 | 0.698 |
| Highest-score | 1,773 | 0.484 | 1,230 | 0.694 |

The three policies name different flaws on 263 photographs (7.2 percent of the holdout). Coverage is the same for all three because each one names a flaw exactly when at least one score has reached its cutoff.

Reported separately from coverage:

- Uncertain prompt: 8.1 percent of photographs (a score sits in the unsure band and nothing has fired).
- Clear prompt: 43.5 percent of photographs.

## Task 6 — Figures and tables

All of these were drawn from the saved scores, the saved training history, or the recomputed pixel rules. Example photographs are real VizWiz files. The montage is local only.

| File | Contents |
| --- | --- |
| `experiments/figures/confusion_rules.png` and `.pdf` | Per-label confusion, pixel rules |
| `experiments/figures/confusion_frozen.png` and `.pdf` | Per-label confusion, frozen MobileNet |
| `experiments/figures/confusion_finetuned.png` and `.pdf` | Per-label confusion, fine-tuned MobileNet |
| `experiments/figures/training_curves.png` and `.pdf` | Historical train and validation loss, and validation macro F1 at 0.5 |
| `experiments/figures/pr_frozen.png` and `.pdf` | Precision-recall curves, frozen probabilities |
| `experiments/figures/pr_finetuned.png` and `.pdf` | Precision-recall curves, fine-tuned probabilities |
| `experiments/figures/threshold_sensitivity.png` and `.pdf` | Validation F1 against the cutoff, fine-tuned scores, with the chosen cutoffs marked |
| `experiments/figures/model_comparison.png` and `.pdf` | Holdout macro F1 for the three methods, with bootstrap intervals |
| `experiments/figures/bootstrap_differences.png` and `.pdf` | Paired macro F1 differences |
| `experiments/figures/examples/holdout_examples.png` | One correct positive, one false positive, and one false negative per label. Gitignored. The photographs are VizWiz images and are not pushed. |
| `experiments/results/summary.json` | Metrics, intervals, guidance, and the example filenames and scores |
| `experiments/results/holdout_predictions.csv` | Per-image votes, labels, scores, and predictions |
| `experiments/results/metrics.csv` | Point estimates |
| `experiments/results/bootstrap_intervals.csv` | Intervals and paired differences |
| `experiments/results/guidance.csv` | Policy counts |

Example rows saved in the JSON, fine-tuned model:

| Kind | Label | Image | Score | Votes | Label | Prediction |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Correct positive | Dark | VizWiz_train_00000024.jpg | 0.946 | 2 | 1 | 1 |
| False positive | Dark | VizWiz_train_00000130.jpg | 0.965 | 0 | 0 | 1 |
| False negative | Dark | VizWiz_train_00000147.jpg | 0.369 | 3 | 1 | 0 |
| Correct positive | Bright | VizWiz_train_00000248.jpg | 0.657 | 3 | 1 | 1 |
| False positive | Bright | VizWiz_train_00000036.jpg | 0.883 | 0 | 0 | 1 |
| False negative | Bright | VizWiz_train_00000781.jpg | 0.018 | 2 | 1 | 0 |
| Correct positive | Blur | VizWiz_train_00000024.jpg | 0.528 | 2 | 1 | 1 |
| False positive | Blur | VizWiz_train_00000012.jpg | 0.420 | 1 | 0 | 1 |
| False negative | Blur | VizWiz_train_00000136.jpg | 0.143 | 2 | 1 | 0 |

Pixel-rule precision-recall curves are not drawn. The blur feature is a variance, and a low variance is the positive decision, so it is not a probability on the same axis as the network scores.

## Statistical interpretation

On this holdout, with thresholds frozen at the validation choices, the fine-tuned MobileNet sits above the frozen head, and both sit above the pixel rules. The paired intervals for those three macro differences exclude zero. The gain from fine-tuning is resolved for bright and blur. It is not resolved for dark: the dark F1 difference interval includes zero, and dark has only 210 positive photographs.

The validation-chosen cutoffs raise holdout macro F1 from 0.568 to 0.626 on the same scores, mostly by refusing dark predictions below 0.90. That comparison is a property of this score distribution. It was not re-tuned on the holdout.

Guidance disagreement is uncommon (263 photographs). When a flaw is named, reviewer support is 0.669 for exposure-first and about 0.69 for the other two policies. That is a statement about the current annotation, not about whether the next photograph is more usable.

No p-value was computed for the bootstrap. The intervals are percentile intervals of the paired resamples.

## Limitations

- One historical training seed. The 0.626 checkpoint was not retrained.
- Ablation A is unmatched. The short unweighted runs use a shorter budget and locked BatchNorm.
- Ablation C is the original sequential run, one seed.
- ResNet-18 seed 0 was started and had not finished when this file was first written. Seeds 1 and 2 were not started. See the status line at the top of the ResNet section after the run ends.
- ResNet fine-tuning unfreezes `layer4`, which is the last residual stage, rather than four MobileNet modules.
- The published latency times real holdout tensors. A zero-tensor timing is not compared with it.
- Example photographs stay on this machine. The repository stores their filenames and scores.
- The classroom pilot was not run. Nothing here is a user-satisfaction result or a retake-success result.
- Reviewer votes are the training definition of a flaw. Agreement with those votes is not proof that text is readable, that the object is identified, or that a spoken instruction improved the next frame.
- Bright remains the weakest label (fine-tuned F1 0.511, support 191).

## Reproduction commands

From the repository root, with the project virtual environment:

```bash
MPLCONFIGDIR=/tmp/mpl-secondsight .venv/bin/python experiments/analyze.py
.venv/bin/python experiments/train_resnet18.py --seed 0 --epochs-head 3 --epochs-finetune 7
```

`analyze.py` reads `research/predictions/*_holdout.csv`, `research/predictions/*_val.csv`, `results/baseline_thresholds.json`, and `results/training_history.json`. It writes `experiments/results/` and `experiments/figures/`. It does not write into `checkpoints/` or `results/`.

`train_resnet18.py` writes `experiments/checkpoints/resnet18_seed0/history.json` after every epoch and `best.pt` when validation macro F1 at 0.5 improves. When the run finishes it writes `evaluation.json`.

The short hard and soft runs are already recorded in `research/results/controlled/hard_soft.json`. Their trainer is `research/train_controlled.py`. Re-running it is optional; this document quotes the file that already exists.

## Generated files

Charts and tables listed in Task 6, plus:

- `experiments/analyze.py`
- `experiments/train_resnet18.py`
- `experiments/RESEARCH_RESULTS.md`
- `experiments/checkpoints/resnet18_seed0/history.json` while training is in progress
- `experiments/checkpoints/resnet18_seed0/best.pt` when a validation score improves
- `experiments/checkpoints/resnet18_seed0/evaluation.json` when training and holdout scoring finish

`experiments/figures/examples/` is listed in `.gitignore` because it contains VizWiz photographs.
