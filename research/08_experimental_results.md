# Experimental results

Numbers below were computed in this upgrade. The comparison table is `research/results/model_comparison.csv`.

Reproduced holdout macro F1: rules 0.462, frozen head 0.582 with its own validation thresholds, fine-tuned network 0.626.

Additional fine-tuned operating points on the same holdout: fixed 0.5 gives 0.568; precision floor 0.50 gives 0.591; temperature scaling then F1 gives 0.624.

Guidance support rates, same scores: exposure-first 0.669, blur-first 0.698, highest fired score 0.694, close-score abstention 0.675. The paired test is in `research/results/statistical_analysis.csv`.

A separate unweighted run, seed 0, one head epoch and two fine-tune epochs, with frozen BatchNorm locked, finished in `research/checkpoints/`. The saved file is the last epoch. Thresholds were chosen on that model's validation scores only. On the same 3,660 holdout photographs, hard-label macro F1 is 0.642 (dark 0.631, bright 0.534, blur 0.760) and soft-label macro F1 is 0.647 (dark 0.649, bright 0.524, blur 0.769). Final losses: hard train 0.2062 and validation 0.2293; soft train 0.2621 and validation 0.2754. The soft targets are votes divided by five, so those losses are on a different scale from the hard losses and from the historical weighted loss. This recipe is separate from the saved 0.626 checkpoint.

Not executed: focal loss, ResNet-18, EfficientNet, a handcrafted-feature hybrid, and a three-seed comparison at the historical 3+7 epoch budget.
