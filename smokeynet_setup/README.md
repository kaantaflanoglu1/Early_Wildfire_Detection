# Early Wildfire Smoke Detection from Fixed Mountaintop Cameras

CS 423 Computer Vision, Fall 2026, Track A. Eylül Karagöz, Kaan Taflanoğlu, Caner Özcan.

We compare three methods on FIgLib (HPWREN) under one protocol:

| Method | Input | Script |
|---|---|---|
| OpenCV baseline | current + previous frame, frame differencing, HSV grey/white rules, morphology | `04_opencv_baseline.py` |
| ResNet-34 (single frame) | current frame, 24 tiles, frozen ImageNet ResNet-34 features, attention pooling | `05_train.py` |
| ResNet-34 + LSTM (temporal) | previous + current frame, same features and head, LSTM over the two time steps | `05_train.py` |

The two deep models share the same backbone, projection, LSTM, attention pooling and classifier. The only difference is the number of time steps given to the LSTM (1 vs 2), so the comparison isolates the effect of temporal information.

## Setup

With the existing uv project (recommended):

```bash
uv sync --locked
source .venv/bin/activate
```

Without uv: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

## Reproduce

```bash
python 01_download.py --n 100
python 02_manifest.py --verify
python 03_cache_features.py
python 04_opencv_baseline.py
python 05_train.py
python 06_evaluate.py
```

| Step | Output |
|---|---|
| `01_download.py` | `data/raw/<sequence>/` JPEGs, `data/selected_sequences.txt` |
| `02_manifest.py` | `data/manifest.csv`, `data/split_summary.csv`, `data/leakage_checks.csv`, `data/excluded.csv` |
| `03_cache_features.py` | `data/resized/`, `data/features/<sequence>.npy` (frames × 24 tiles × 512) |
| `04_opencv_baseline.py` | `runs/preds_opencv.csv`, `runs/opencv_tuning.csv` |
| `05_train.py` | `runs/preds_<model>.csv`, weights, training histories, `runs/train_log.json` |
| `06_evaluate.py` | `results/results_table.md`, per-seed results, figures |

## Protocol

- Labels come from FIgLib file names (`<timestamp>_<offset>.jpg`): offset < 0 is no smoke, offset ≥ 0 is smoke.
- Night-time and monochrome sequences are excluded automatically (`data/excluded.csv`).
- Sequences that share a camera or a fire event are linked into groups; whole groups are assigned to train/val/test (~70/15/15). `data/leakage_checks.csv` shows zero camera and event overlap between all split pairs.
- A frame is evaluated only if the previous frame of the same sequence exists within 90 s, so all three methods are scored on the same frames.
- Thresholds and OpenCV parameters are selected on validation only: best validation F1 (ties broken by lower FPR), and a second operating point at 5% validation FPR.
- Detection delay: minutes from the first visible smoke to the first alarm at or after it. Alarms before onset count as false positives. Fires seen by several cameras are merged into one event (earliest onset, earliest correct alarm).
- Deep models are trained with seeds 17, 42 and 73; results are mean ± std.

## Data

FIgLib, HPWREN, University of California San Diego, CC BY-NC 4.0. Data courtesy of HPWREN, University of California San Diego (https://www.hpwren.ucsd.edu/). HPWREN data are not intended to be used as a decision-making tool, or as a replacement for such tools. Raw data and weights are not included in this archive; run `01_download.py`.

## References for reused code and models

- ResNet-34 ImageNet weights: torchvision.
- SmokeyNet (Dewangan et al., 2022) motivated the tiling and the CNN + LSTM design; its code was not used.
