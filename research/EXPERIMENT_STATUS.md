# Experiment status

| ID | What | State |
| --- | --- | --- |
| Audit | `01_repository_audit.md` | written |
| Literature | verified papers only | written |
| EDA | full annotation files, all images present | executed |
| E1 rules | holdout macro F1 0.462 | reproduced |
| E2 frozen head | 0.582 with its own validation thresholds | reproduced |
| E3 fine-tune | 0.626 | reproduced |
| BN lock | `tests/test_bn.py` | verified; historical checkpoint not retrained |
| E4 vs E5 | unweighted hard vs soft, 1+2 epochs, seed 0, BN locked | executed. Holdout macro F1 0.642 hard and 0.647 soft, thresholds fit on each model's own validation scores. Different recipe from the saved 0.626 checkpoint. Details in `results/controlled/hard_soft.json` |
| E6 focal |  | not run |
| E7 ResNet-18 and others |  | not run |
| E8 hybrid features |  | not run |
| T1–T5 | `06_threshold_analysis.md` | executed |
| P1–P3, P5 | `07_guidance_policy_analysis.md` | executed |
| P4 calibrated policy as a separate speaker | temperature was fit; the F1 operating point did not improve | partially executed |
| Three random seeds |  | not run |
| Bootstrap on detection F1 |  | not run; the guidance contrast has a 5,000-draw interval |
| External datasets |  | blocked, files not present |
| Distortion probe | 40 holdout files | executed |
| Grad-CAM |  | not run; VizWiz frames were not exported |
| Human pilot | protocol and empty template | not recruited |
| Live app | unchanged by the research scripts | preserved |

Negative results that were executed: a precision floor of 0.50 lowers macro F1 to 0.591; validation temperature scaling does not beat the stored F1 thresholds (0.624 against 0.626); applying the fine-tuned thresholds to the frozen model is not a fair reproduction.
