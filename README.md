# Ad click fraud detection and conversion prediction

Can a small neural network rank rare conversions better than logistic regression? On 20,001 later TalkingData clicks, the embedding model raised PR-AUC from **0.195 to 0.256**. Only 45 clicks converted. At the validation-selected threshold, the network flagged 32 clicks and found 11 conversions.

![Conversion model comparison](comparison.png)

## Run locally

Tested with 64-bit Python 3.12.6 on Windows and CPU PyTorch. Run from this directory in PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run.py
.venv\Scripts\python -m unittest -v
```

On Linux use `.venv/bin/python` for the last three commands. The first run fetches only the 4 MB sample if absent and checks its SHA-256. Each run replaces the model files, chart and metrics. Use only trusted local model files. Tests require a completed run.

## Two distinct tasks

- **Conversion ranking** uses the real sample's `is_attributed` label. The logistic model uses sparse one-hot features. The network learns eight-dimensional embeddings for app, device, OS and channel. Both use the same nine numeric features and inverse-frequency class weighting.
- **Suspicious traffic** uses per-IP burst and cadence rules. A seeded simulation supplies known bot labels. The real sample provides no fraud ground truth. The benchmark measures rule throughput on real clicks without assigning them fraud labels.

## Code and artifacts

| File | Purpose |
| --- | --- |
| features.py | Sample verification, stable chronological ordering, prior activity and split boundaries |
| models.py | Train-only encoding, scaling, embedding network and CPU optimization |
| rules.py | Traffic simulation, rolling rules and two-process benchmark |
| run.py | Training, threshold selection, evaluation and chart generation |
| test_project.py | History consistency, rule boundaries and artifact replay |
| pipeline.joblib | Shared category encoder, scaler and fitted logistic regression |
| network.pt | Network dimensions and weights |
| metrics.json | Full precision results, cutoffs, timestamps and confusion matrices |

See [the experiment report](FINAL_REPORT.md) for methodology, timings, and limitations. The reload test demonstrates inference using chronological history.

## Data and attribution

The [TalkingData Kaggle competition](https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/data) is the original data source. The [pinned public sample](https://github.com/yash110595/TalkingData-Adtracking-Fraud-Detection/blob/fb762caf99565f8cd09f6cd27897be5fcd14a7e2/train_sample.csv) matched a [second copy](https://github.com/gyanadata/TalkingData-Fraudulent-Click-Prediction/blob/a8126c21b7d7c277c8c771002622e2dab9693c08/train_sample.csv) byte for byte. The CSV is excluded from Git. Observe the original dataset terms.

Independent implementation informed by [indie-researcher's main.py](https://github.com/indie-researcher/talkingdata-adtracking-fraud-detection/blob/443a3fef8035fa44264b83e6cc0cbd0560da366e/main.py), specifically typed ingestion, time ordering, grouped intervals, embedding architecture and ROC-AUC evaluation. This project uses past-only counts, a smaller network and a separate synthetic rules experiment.

