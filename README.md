# SecondSight

SecondSight looks at a photo and speaks one short suggestion when the picture is too dark, too bright, or blurry. The photographer keeps the decision.

The research question is whether that specific sentence produces more usable first retakes than “Please try taking the photo again,” when both conditions use the same detector. This repository contains the detector, the baseline, the local app, and the course report. The classroom pilot has not been run. No participant data were collected.

## What the model can and cannot say

The three labels are darkness, excessive brightness, and blur. They come from the VizWiz quality votes in Chiu, Zhao, and Gurari (CVPR 2020): a flaw counts when at least two of five crowd workers marked it. Exposure is spoken before blur.

A sharp photo of the wrong side of a box can still pass. The model does not check framing, object identity, or whether text is readable.

## Try the assistant

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

The app loads the fine-tuned network in `checkpoints/secondsight.pt`. It does not substitute the brightness and sharpness rules. **Start and hear how to use this** speaks the instructions. When they finish, say **take the photo**. The page hears that command and uses the visitor's camera, then plays the suggestion out loud. **Take a photo** still works as a button. The same words are written on the page. Dropping a photograph scores that file the same way. **Replay** plays the recording again. Turn speech off when a screen reader is already reading the page, so the sentence is spoken once.

```bash
python app.py --public
python scripts/open_public_link.py
```

`--public` hides the button that would photograph the computer running the model. `open_public_link.py` prints a public link and keeps it open. The link works while this computer is on and both commands are still running. The photo is scored in memory and is not saved. A local run without `--public` also offers **Capture from this computer's camera**, which uses ffmpeg on this Mac.

Photos are passed through the page as PNG so the startup check does not soften a sharp picture into a blur decision. Local traffic is kept off an HTTP proxy, which otherwise makes Gradio exit as soon as it prints the address. The spoken file is made with macOS `say` when that command exists, and with espeak otherwise. If neither exists, the written sentence remains and the browser voice is the fallback.

`samples/` holds synthetic drawings used by the unit tests. They are not VizWiz images and they are not the demo.

## Train and evaluate

The official VizWiz test file does not include flaw votes. Reported scores use a frozen 15 percent of the official training filenames, chosen with a SHA-1 hash before any threshold or checkpoint is selected. Official validation chooses the checkpoint and the decision thresholds, so those validation numbers are optimistic. The holdout is not used for training, thresholds, or checkpoint selection.

```bash
python scripts/download_vizwiz.py
python -m secondsight.train
python -m secondsight.evaluate
```

`download_vizwiz.py` fetches the public annotation JSON and the train and validation image archives from the VizWiz site. The archives are large (about 10.5 GB and 3.5 GB). They are gitignored. Do not commit VizWiz photographs.

## Report

```bash
cd report
tectonic report.tex
tectonic slides.tex
```

`report/report.tex` inserts the holdout table only after `evaluate` has written `results/results_auto.tex`.

## Layout

| Path | Role |
| --- | --- |
| `secondsight/prompts.py` | The sentences the app can speak |
| `secondsight/baseline.py` | Dark fraction, bright fraction, Laplacian variance |
| `secondsight/model.py` | MobileNetV3-Small with three independent scores |
| `secondsight/train.py` | Frozen head, then the last blocks |
| `secondsight/evaluate.py` | Holdout comparison and latency |
| `app.py` | Local spoken assistant |
| `report/` | Course report and slides |

## Data terms

Annotations and images belong to the VizWiz project. This repository links to them and does not redistribute the photographs. See [vizwiz.org](https://vizwiz.org/) and the image-quality release described by Chiu, Zhao, and Gurari.
