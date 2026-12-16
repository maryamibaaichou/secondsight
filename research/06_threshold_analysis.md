# Thresholds and calibration

All cutoffs were chosen on the 7,750 official validation photographs, or were fixed before looking at the holdout. The 3,660-photo holdout was only scored. Source: `research/results/thresholds/thresholds.json`.

## Operating points, fine-tuned network

| Rule | Dark / bright / blur cutoffs | Holdout macro F1 |
| --- | --- | ---: |
| T1, fixed 0.5 | 0.50 / 0.50 / 0.50 | 0.568 |
| T2, max validation F1, also the stored checkpoint | 0.90 / 0.65 / 0.375 | 0.626 |
| T3, precision at least 0.50, then highest recall | chosen on validation | 0.591 |
| T4, temperature on validation, then max F1 | temperatures 1.4, 1.4, 1.2 | 0.624 |

T1 raises dark recall to 0.729 and drops dark precision to 0.362. That is the miss-versus-false-alarm trade. It lowers macro F1. T3 is the rule that, on an earlier run, pushed blur to the bottom of the grid. It does not beat T2. T4 does not beat T2 either.

## Calibration

Scores are not treated as calibrated probabilities. Expected calibration error on the holdout, 15 bins, against the two-of-five label:

| Label | ECE, raw | ECE after temperature | ROC AUC | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Dark | 0.081 | 0.102 | 0.924 | 0.664 |
| Bright | 0.050 | 0.062 | 0.888 | 0.500 |
| Blur | 0.045 | 0.028 | 0.870 | 0.837 |

Temperature was fit by validation negative log likelihood. It made blur's ECE smaller and dark's ECE larger. Average precision is unchanged by a monotone temperature, which is why the ranking metrics match before and after. Brier score against the vote fraction (votes/5), not against the binary label, is 0.051 dark, 0.038 bright, and 0.080 blur.

## Selective decisions

T5 abstains when a score sits in the existing 0.10 band under its stored cutoff. On the holdout, coverage of label-decisions is in the JSON under `T5_selective_on_stored_thresholds`. Abstaining there is the spoken unsure rule, not a risk guarantee of the kind Geifman and El-Yaniv fit on a calibration set.
