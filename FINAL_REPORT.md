# Experiment report

The CPU pipeline completed in **19.05 seconds** with the sample cached, including imports, training, evaluation, multiprocessing and chart generation. All three tests passed. Reloaded models reproduced both held-out confusion matrices. No full dataset was downloaded.

## Real sample · conversion prediction

The 100,000 clicks contain 227 attributed conversions. Kaggle authentication was unavailable. Two public copies matched SHA-256 `4002317e4162b3c27e4b40f604afd9f7b6f1c91e97674114279c3409a8a05b2a`. Direct verification against Kaggle remains unavailable. See [source links](README.md#data-and-attribution).

| Chronological partition | Clicks | Conversions |
| --- | ---: | ---: |
| Training | 70,000 | 164 |
| Threshold validation | 9,999 | 18 |
| Final holdout | 20,001 | 45 |

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Fit (s) | Batch (ms) | µs/row |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | .9807 | .1946 | .2174 | .1111 | .1471 | .689 | 2.191 | .110 |
| Embedding network | .9936 | .2558 | .3438 | .2444 | .2857 | 3.885 | 2.159 | .108 |

PR-AUC uses trapezoidal integration of the precision-recall curve. The holdout positive rate was 0.225%. Each threshold maximized validation F1. Logistic regression at 0.998548 returned 5 true positives, 18 false positives and 40 misses. The network at 0.999277 found six additional conversions in aggregate with three more false positives, missing 34. Class weighting makes scores unsuitable as calibrated probabilities. Use the precise thresholds in [metrics.json](metrics.json).

Inference is the median of 20 warmed calls on the entire preprocessed holdout. Per-row cost is amortized. Fit times exclude feature preparation. Timings depend on hardware and load.

### Engineering choices

- Read only required columns with unsigned integer IDs. Exclude attributed time. Stable-sort timestamps and keep ties within partitions. Use file order within a timestamp.
- Compute prior IP clicks, elapsed seconds, first-seen indicator, prior device pair counts with IP, app and OS, cyclical hour and weekday. Apply log1p to counts and gaps. Float32 features and sparse one-hot encoding limit memory use.
- Historical counters advance through validation and holdout using earlier observed clicks only. Fit vocabularies and scaling on training rows alone. Unknown categories use zero vectors.
- Compare balanced liblinear against a 48-unit ReLU layer with 10% dropout and four embedding tables. Train five CPU epochs with AdamW, learning rate 0.005, batches of 1,024, seed 42 and positive weight 69,836/164.

## Synthetic traffic · suspicious-click rules

Seed 42 generated 100 clicks each for 900 simulated human IPs and 100 bot IPs, including 20 slower bots and 30 high-activity human IPs. Flag six or more clicks in an inclusive ten-second window or four consecutive one-second intervals. The ranking score counts triggered rules.

| Clicks | Bot clicks | ROC-AUC | PR-AUC | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 10,000 | .8482 | .8110 | .8880 | .7061 | .7867 |

The rules flagged 7,061 bot clicks and 891 human clicks, missing 2,939 bot clicks. The simulation favors timing rules by design. Slow bots and shared IPs remain risks. These metrics cannot establish real fraud performance.

## Real sample · multiprocessing benchmark

| Rule scoring mode | Median seconds | Clicks/s |
| --- | ---: | ---: |
| Sequential | .11553 | 865,568 |
| Two processes | .10158 | 984,455 |

**1.137× speedup** across five timed passes using the ratio of medians. IP parity assigns complete histories to workers. Timing includes partitioning, process communication and reconstruction in original order. It excludes input preparation and pool startup. All five outputs matched sequential scoring exactly. The small difference could reverse under different system loads or with cold workers.

## Limitations and next checks

Only 18 validation positives informed thresholds and 45 positives informed final performance. More time windows would help quantify uncertainty. Sample gaps understate actual traffic frequency. The experiment assumes labels are mature at training time and does not simulate attribution delays. Production evaluation would require timestamped label availability and independently reviewed fraud labels.
