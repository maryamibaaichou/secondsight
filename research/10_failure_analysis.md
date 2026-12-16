# Failures

The historical evaluation names two holdout files. They were not opened for a new visual reading in this upgrade, and they are not copied here as images.

`VizWiz_train_00013965` receives a dark score of about 1.00 and the workers did not mark dark. `VizWiz_train_00008768` is marked bright and receives a bright score of about 0.00006.

Under the exposure-first policy, bright sentences are supported on 103 of 210 times they are spoken. That is a precision of 0.490. The policy also, on 88 of the 263 double alerts, speaks an unsupported exposure flaw while a supported blur stays unspoken.

Grad-CAM was not run. A map was not going to be offered as a cause. Black padding is still a plausible shortcut for darkness because the letterbox is black, and that hypothesis was not tested with a padding ablation.

A sharp photograph of the wrong side still passes, because framing, identity, and readable text are not outputs.
