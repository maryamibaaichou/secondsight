# Guidance policies

Same fine-tuned scores, same stored thresholds, 3,660 holdout photographs. No retraining. "Supported" means at least two annotators marked the issue that was spoken. It does not mean the next photograph got better.

## Policies

| Policy | Coverage | Supported advice | Unsupported per 100 photos | Missed-warning rate |
| --- | ---: | ---: | ---: | ---: |
| P1 exposure-first, the app | 0.484 | 0.669 | 16.0 | 0.195 |
| P2 blur-first when both fire | 0.484 | 0.698 | 14.6 | 0.195 |
| P3 highest fired score | 0.484 | 0.694 | 14.8 | 0.195 |
| P5 abstain if the top two fired scores differ by under 0.05 | 0.463 | 0.675 | 15.0 | 0.242 |

P5's gap of 0.05 was fixed before the holdout was read for this comparison. It abstains more and misses more warnings. It does not raise support enough to prefer it over P1 on this split.

Bright advice is the weak instruction under P1: 210 spoken, 103 supported, precision 0.490. Blur under P1: 1,394 spoken, 970 supported, precision 0.696.

## When blur and an exposure alert both fire

263 photographs. Paired counts of whether the spoken issue was supported:

| Only exposure supported | Only blur supported | Both | Neither |
| ---: | ---: | ---: | ---: |
| 37 | 88 | 108 | 30 |

Exposure-first was supported on 145 of the 263. Blur-first was supported on 196. The paired difference, blur minus exposure, has mean 0.194. A 5,000-draw percentile bootstrap 95 percent interval is 0.110 to 0.274. Exact McNemar two-sided p-value on the 37 versus 88 discordant pairs is 5.8×10^-6.

This was the pre-specified paired comparison. It says the exposure-first rule, on this holdout, more often names an exposure flaw the workers did not mark and stays silent about a blur they did mark. It does not say that speaking blur would have produced a better retake. That would need the pilot, which has not been run.

## A 0.002 change of score

Thresholds 0.900, 0.650, 0.375.

Example A, dark 0.899, bright 0.010, blur 0.380: only blur fires. The sentence is "The picture looks blurry. Pause and hold the camera steady."

Example B, dark 0.901 and the same bright and blur scores: dark and blur both fire. The sentence becomes "Try adding light first, then take another photo."

The priority rule, not a large change in the photograph, selects the instruction.
