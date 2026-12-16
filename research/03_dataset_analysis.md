# Dataset analysis

Computed by `research/compute_dataset.py` from the local annotation files and image headers. Every official training and validation file was present on disk. No photograph is copied into this document.

## Files

| Split | Records | Images missing | Dark | Bright | Blur |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official train | 23,431 | 0 | 1,367 (5.83%) | 1,248 (5.33%) | 9,552 (40.77%) |
| Fit, used for weights | 19,771 | 0 | 1,157 (5.85%) | 1,057 (5.35%) | 8,086 (40.90%) |
| Historical holdout | 3,660 | 0 | 210 (5.74%) | 191 (5.22%) | 1,466 (40.05%) |
| Official validation | 7,750 | 0 | 476 (6.14%) | 476 (6.14%) | 3,279 (42.31%) |
| Official test | 8,000 | not used | no flaw votes | no flaw votes | no flaw votes |

The positive rule is at least two votes out of five. The historical holdout is a SHA-1 slice of the official training filenames. It is the split behind `results/metrics.json`. It is not an untouched official test set. Train and validation filenames do not overlap. No filename is repeated inside train or inside validation.

## Co-occurrence on the fit split, two-of-five

Dark and blur: 582. Bright and blur: 676. Dark and bright: 103. Photographs with at least two of the three flaws: the fit co-occurrence block in `data_statistics.json`. A softmax would force a dark-and-blurry photograph to split one probability. The workers marked both, so the head uses three independent sigmoids.

## Votes and disagreement, official train

Dark votes are 0 on 19,100 photographs and 5 on 129. The counts from 1 through 4, where workers did not agree, are 4,202 for dark, 4,082 for bright, and 12,280 for blur. A hard label at two votes throws that margin away. A soft target of votes/5 keeps it. Those are different targets. Soft scores are not the probability of clearing the two-vote rule.

## Resolution

All 23,431 training images were measured from the file header. Median size is 968 by 1,296, median aspect 0.75. Width runs from 10 to 2,592 pixels. The network then letterboxes to 224. A 10-pixel-wide file is a real file in this collection, not a synthetic example.

## Why accuracy is the wrong headline

A classifier that never predicts darkness is correct on about 94 percent of official training photographs, because darkness is 5.83 percent. The reported detection number is the unweighted mean of the three F1 scores.

## Figures

`research/figures/dataset/` holds the fit-split class counts, co-occurrence counts, vote histogram, and disagreement counts. The underlying numbers are `research/data_statistics.csv` and `research/data_statistics.json`.
