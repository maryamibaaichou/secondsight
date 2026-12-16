# Progress

Completed and written up: audit, literature with verified citations, full annotation EDA, reproduction of the three historical holdout scores, guidance policies, threshold and calibration comparisons, architecture counts, a 40-image distortion probe, BN unit test, and an experimental wording mode that does not change the live app.

The short hard-versus-soft run finished. Seed 0, one head epoch and two fine-tune epochs, unweighted loss, BatchNorm locked. Holdout macro F1 is 0.642 for hard labels and 0.647 for soft labels. The files are under `research/checkpoints/` and `research/results/controlled/hard_soft.json`. That recipe is separate from the saved 0.626 checkpoint.

Not run: focal loss, ResNet-18, hybrid features, extra seeds, Grad-CAM, external datasets, participant recruitment.

Resume training with the commands in `REPRODUCE.md`. Do not point training at `checkpoints/secondsight.pt`.
