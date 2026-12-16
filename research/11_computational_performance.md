# Computational performance

Counted on this machine. Not a phone.

| Quantity | Value | Scope |
| --- | --- | --- |
| Parameters | 1,520,931 | MobileNetV3-Small with a 3-logit head |
| Trainable, backbone frozen | 593,923 | head only |
| Trainable, last four blocks | 1,330,411 | historical fine-tune |
| FLOPs, one image | 110,978,944 | `FlopCounterMode`, its own convention |
| Forward-pass median | 3.8 ms | 200 holdout tensors already on the Apple GPU, warm-up excluded |
| Forward-pass 95th percentile | 4.2 ms | same measurement, rerun written into `results/metrics.json` |
| Decision rule | not separately timed | a few comparisons in Python |
| Speech | not timed | audio file from macOS say or espeak; browser voice only if that file is missing |
| File open, letterbox, camera capture | not in the 3.8 ms | the app does these as well |

Peak memory was not instrumented. The 3.8 ms figure is the network step only.
