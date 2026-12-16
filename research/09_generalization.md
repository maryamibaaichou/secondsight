# Generalization and a distortion probe

## Independent labeled sets

Official VizWiz test labels are not in `data/annotations/test.json`. ORBIT and LIVE-Meta VI-UGC were not downloaded. LIVE-Meta contains photographs from visually impaired photographers, including images that can overlap the VizWiz collection, so it would not have been an automatic external test even if the files had been present. No cross-dataset accuracy is reported.

## Distortions on 40 holdout files

`research/compute_robustness.py` took the first 40 historical-holdout files on disk, not a random sample, and scored `checkpoints/finetuned.pt` before and after a synthetic change. No new human label was assigned.

Mean change in score:

| Distortion | Dark | Bright | Blur |
| --- | ---: | ---: | ---: |
| Brightness × 0.45 | +0.272 | -0.037 | +0.045 |
| Brightness × 1.8 | -0.016 | +0.218 | +0.053 |
| Gaussian blur, radius 3 | +0.011 | -0.000 | +0.243 |

The matching score moves in the direction of the distortion. Darkening also lifts the blur score a little. This is a sensitivity check on forty files. It is not a robustness benchmark with human judgments, and it is not evidence about a new population of photographers.
