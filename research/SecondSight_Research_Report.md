# SecondSight research report

The compiled PDF is `research/SecondSight_Research_Report.pdf`, built from `SecondSight_Research_Report.tex`. This note is the same argument.

The fine-tuned MobileNetV3-Small reproduces a holdout macro F1 of 0.626 on 3,660 filename-holdout photographs. The pixel rules reproduce 0.462. The frozen head reproduces 0.582 only with thresholds fit to its own validation scores (0.800, 0.775, 0.450). Using the fine-tuned cutoffs on the frozen scores yields 0.562, which is a threshold mismatch.

When blur and an exposure alert both fire (263 photographs), blur-first advice is supported by the two-of-five vote on 196 photographs and exposure-first advice on 145. The paired difference is 0.194, bootstrap interval 0.110 to 0.274, exact McNemar p = 5.8e-6. A dark score of 0.899 versus 0.901, with blur at 0.380, switches the spoken sentence from holding the camera steady to adding light first.

Fixed threshold 0.5 scores macro F1 0.568. A precision floor of 0.50 scores 0.591. Temperature scaling does not beat the stored cutoffs (0.624 versus 0.626) and increases dark ECE from 0.081 to 0.102.

A separate unweighted run, one head epoch and two fine-tune epochs, seed 0, scores holdout macro F1 0.642 with hard labels and 0.647 with soft labels. Those weights are the last epoch, and that recipe is separate from the saved 0.626 checkpoint.

No volunteer comparison of the sentences was run. Mandal et al. (IEEE TIP 2023, DOI 10.1109/TIP.2023.3282067) already built distortion guidance on a different dataset. Their numbers are not these numbers.

Chapter files: `01` through `11` in this directory, plus `human_study/protocol.md`.
