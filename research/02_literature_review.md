# Literature review

Citations are in `research/references.bib`. A cell that says "not re-measured" was not copied from a table during this session. SecondSight is not ranked against those papers. The datasets and decision rules differ.

## Chiu, Zhao, and Gurari, CVPR 2020

They define quality flaws on VizWiz photographs and release the vote counts this project uses. A flaw counts at two votes out of five. The flaws include blur, brightness, darkness, framing, obstruction, rotation, and others. SecondSight keeps only darkness, brightness, and blur, because those three map to one physical action. Framing is common in their analysis and is not one of our outputs. Their official test file, as shipped in this repository, has filenames and no flaw votes.

## Mandal, Ghadiyaram, Gurari, and Bovik, IEEE TIP 2023

Verified from the paper PDF header and abstract (DOI 10.1109/TIP.2023.3282067, arXiv:2305.08066). They study technical quality of photographs taken by visually impaired people: focus blur, motion blur, overexposure, underexposure, and noise. They built LIVE-Meta VI-UGC, described in the body as 39,660 images and 39,660 patches, with about 2.7 million ratings. Their model predicts quality and distortion and a prototype turns that into guidance such as holding the phone steady or changing the light. They explicitly leave semantic quality, including framing, for later, and they say a claim about visually impaired photographers needs studies with those photographers.

This is the closest published system. It is not the same experiment. Their images are not the VizWiz-QualityIssues vote files. Their guidance was not compared, in the pages read here, against a generic retake while holding the detector fixed. SecondSight does not claim a better quality predictor than theirs. No LIVE-Meta images were downloaded for this upgrade, so there is no cross-dataset number.

## Howard et al., ICCV 2019, and the pieces inside the network

MobileNetV3-Small is the backbone already in `secondsight/model.py`. MobileNetV2 (Sandler et al., CVPR 2018) supplies the inverted residual. Squeeze-and-excitation (Hu, Shen, and Sun, CVPR 2018) supplies the channel gate. The implemented head replaces the 1,000-way layer with three logits and a sigmoid each. ImageNet top-1 figures from Howard et al. were not re-copied here.

## Peterson et al., ICCV 2019

They train on full human label distributions (CIFAR-10H, pages 9617–9626) and report more human-like uncertainty and better generalization than hard labels on their own shifts. The targets are a single-label distribution over object classes. SecondSight's soft target is different: for each flaw, votes divided by five, and the three flaws are not normalized together. Their finding is a reason to run the comparison. It is not a result on VizWiz.

## Geifman and El-Yaniv, NeurIPS 2017

They add a reject option to a trained network so that a user-chosen risk is met by abstaining. Their ImageNet coverage claim is about their classifier, not this one. The guidance experiment here uses a pre-specified score gap of 0.05 and the existing 0.10 band. Those rules were not fit to guarantee a risk on the holdout.

## Photography systems already in the course report

Bigham et al. (UIST 2010) send the photograph and a question to another person. The answer can arrive after the object is put away. Brady et al. (CHI 2013) describe everyday visual challenges; the course report cites 5,329 people and 40,748 questions from that paper. EasySnap (Jayant et al., ASSETS 2011) gave audio during the shot. Sighted raters preferred it in 58 percent of pairs, and the camera changed along with the words. Vázquez and Steinfeld (TOCHI 2014, DOI 10.1145/2651380) studied aiming, including direction. SecondSight does not say "move left."

## What was not found as a single prior experiment

A search of these papers did not show one study that combines VizWiz two-of-five votes, soft vote fractions, a frozen-versus-fine-tuned MobileNetV3 comparison, and a paired test of exposure-first against blur-first wording on the same scores. That is a description of what this repository measures. It is not a claim that nobody else has studied any piece of it. Mandal et al. already give distortion-specific guidance. Peterson et al. already train on human uncertainty. The open question this project stated, and has not answered with volunteers, is whether one specific sentence produces a better next photograph than a generic retake when the detector is held fixed.

## Papers not verified in this session

ORBIT was not downloaded. No 2024–2026 paper was added beyond the sources above, because a citation was not read. The comparison table leaves those rows empty rather than filling them from memory.
