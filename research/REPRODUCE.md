# How to rerun the research scripts

From the repository root, with the project virtualenv:

```bash
python -m unittest tests.test_bn tests.test_core tests.test_study_mode -q
python research/compute_dataset.py
python research/compute_predictions.py
python research/compute_guidance.py
python research/compute_thresholds.py
python research/compute_architecture.py
python research/compute_robustness.py
python research/train_controlled.py --target hard --seed 0 --epochs-head 1 --epochs-finetune 2
python research/train_controlled.py --target soft --seed 0 --epochs-head 1 --epochs-finetune 2
```

`compute_predictions.py` reads `checkpoints/` and writes `research/predictions/`. It does not modify the checkpoints. The short training run writes `research/checkpoints/` only.

Official test labels are absent. Do not score `test.json` as if it had flaw votes. Do not choose thresholds on the historical holdout.

Matplotlib is required for the figures and is installed in the project virtualenv used for this run. It is not required by `app.py`.
