# Early Wildfire Smoke Detection from Fixed Mountaintop Cameras

CS 423 Computer Vision, Fall 2026, Track A. Eylül Karagöz, Kaan Taflanoğlu, Caner Özcan.

We evaluate three baselines and a SmokeyNet adaptation on the same FIgLib (HPWREN) split.

| Method | Input | Script |
|---|---|---|
| OpenCV baseline | current + previous frame, frame differencing, HSV grey/white rules, morphology | `04_opencv_baseline.py` |
| ResNet-34 (single frame) | current frame, 24 tiles, frozen ImageNet ResNet-34 features, attention pooling | `05_train.py` |
| ResNet-34 + LSTM (temporal) | previous + current frame, same features and head, LSTM over the two time steps | `05_train.py` |
| SmokeyNet adaptation | previous + current frame, frozen ResNet-34 features, tile-wise LSTM and a small ViT | `09_train_smokeynet.py` |

The two ResNet baselines share the same backbone, projection, LSTM, attention pooling and classifier. The only difference is the number of time steps given to the LSTM (1 vs 2), so the comparison isolates the effect of temporal information.

## Reproduce the team split

Use Python 3.11 and run these commands from the repository root. The original team package is preserved in commit `777fe0d`. See the [project plan](PROJE_PLANI.md) and [integration plan](ENTEGRASYON_PLANI.md) for the experiment design.

```bash
uv sync --locked
source .venv/bin/activate
python scripts/02_manifest.py
python scripts/01_download.py
python scripts/02_manifest.py --verify
```

The experiments use the same [team_v1 manifest](data/splits/team_v1/manifest.csv). Its SHA-256 is `08699bf8323cd5e7cb7ee7d0d38fa58e01e2d207fbfdee19324ce96e6b46fa6f`. The first check validates the split and frame pairs offline. The final check also decodes every JPEG.

| Split | Sequences | Cameras | Events | Frames | Valid pairs |
|---|---:|---:|---:|---:|---:|
| Train | 52 | 51 | 44 | 4,163 | 4,079 |
| Validation | 11 | 10 | 10 | 839 | 779 |
| Test | 11 | 11 | 9 | 864 | 829 |

- The downloader uses HPWREN sequence archives and falls back to individual JPEGs. Rerun the same command to resume. Only missing or unreadable manifest files are replaced. The old `--n` sampling option has been removed.
- Paths in the manifest are relative to `data/`. Extra pilot images and `data/processed/pilot_manifest.csv` are ignored. One validation sequence has 120-second gaps and contributes no valid pairs.
- Both checks above are read-only. For separate research, `02_manifest.py --new-split NAME` scans **all** local raw data and creates a new folder in `data/splits/`. It refuses to overwrite an existing split. Team scripts remain pinned to `team_v1`.
- The training sequence `20250823_Clubfire_starr-n-mobo-c` has two onset timestamps six minutes apart. The original file offsets and labels are preserved for comparability.

## Baselines

After verification, run the following in order. The first feature extraction downloads torchvision ResNet-34 weights. Keep the same preprocessing and weights across runs. Use a clean feature directory when changing them.

```bash
python scripts/03_cache_features.py
python scripts/04_opencv_baseline.py
python scripts/05_train.py
python scripts/06_evaluate.py
```

| Step | Output |
|---|---|
| `03_cache_features.py` | `data/resized/`, `data/features/<sequence>.npy` (frames × 24 tiles × 512) |
| `04_opencv_baseline.py` | `runs/preds_opencv.csv`, `runs/opencv_tuning.csv` |
| `05_train.py` | `runs/preds_<model>.csv`, weights, training histories, `runs/train_log.json` |
| `06_evaluate.py` | `results/results_table.md`, per-seed results, figures |

To evaluate saved predictions, place the team's `preds_*.csv` files in `runs/` and run step 06 after data verification. Each method and seed must have one row per valid validation and test target (1,608 rows), with the original manifest columns plus `method`, `seed` and `score`. Keep pilot files elsewhere. The evaluator rejects missing, duplicate or inconsistent rows.

Run the offline checks with `python -m unittest discover -s tests -v`.

## SmokeyNet adaptation (24 tiles)

See the [experiment guide](SMOKEYNET_DENEY_PLANI.md) and [reference results](SMOKEYNET_SONUCLARI.md). After environment setup, reproduce the saved scores without downloading images or training a model.

```bash
python scripts/06_evaluate.py --predictions-dir experiments/smokeynet_v1 --metrics-only
```

The [team export](experiments/smokeynet_v1/share/runs/preds_smokeynet.csv) uses `method=smokeynet`. It contains the same scores as `preds_smokeynet_24.csv`. Use only one of these files per evaluation.

### Train from scratch

After the split and JPEG checks, run the following from the repository root. Step 03 is shared with the ResNet baselines. This setup extracts features from the original JPEGs with ImageNet weights, using a clean cache on the first run. The other baseline training scripts are optional for this experiment.

```bash
python scripts/03_cache_features.py --batch 4 --workers 3 --no-save-resized
python scripts/09_train_smokeynet.py check
python scripts/09_train_smokeynet.py train
python scripts/09_train_smokeynet.py test
python scripts/06_evaluate.py
```

The training-only check fits 32 examples from four sequences. Full training starts from fresh weights for seeds 17, 42 and 73. The network combines two consecutive 24 × 512 feature grids with a 128-dimensional LSTM and a two-layer vision transformer. It learns from frame labels. The frozen feature extractor does not update. The training script uses batches of 64, shared left/right tile permutations, weighted BCE, AdamW (learning rate 0.0003), a 40-epoch limit and early stopping after six epochs without validation AP improvement.

The train stage saves histories, selected weights, validation scores and both thresholds under `runs/smokeynet_24/`. The test stage checks these selections before exporting `runs/preds_smokeynet_24.csv` for the shared evaluator. The [pilot notes](SMOKEYNET_PILOT.md) describe the earlier, smaller feasibility experiment.

## Protocol

- Labels come from FIgLib file names (`<timestamp>_<offset>.jpg`): offset < 0 is no smoke, offset ≥ 0 is smoke.
- [Exclusions](data/splits/team_v1/excluded.csv) record four night sequences and two empty sequences.
- Sequences that share a camera or a fire event are linked into groups. Whole groups are assigned to train/val/test (~70/15/15). [Leakage checks](data/splits/team_v1/leakage_checks.csv) show zero camera and event overlap between all split pairs.
- A frame is evaluated only if the previous frame of the same sequence exists within 90 s, so all four methods are scored on the same frames.
- Thresholds and OpenCV parameters are selected on validation only. Report the best validation F1 (ties broken by lower FPR) and a second operating point with at most 5% validation FPR.
- Detection delay: minutes from the first visible smoke to the first alarm at or after it. Alarms before onset count as false positives. Fires seen by several cameras are merged into one event (earliest onset, earliest correct alarm).
- Deep models are trained with seeds 17, 42 and 73. Reported results are mean ± std.

## Data

FIgLib, HPWREN, University of California San Diego, CC BY-NC 4.0. Data courtesy of HPWREN, University of California San Diego (https://www.hpwren.ucsd.edu/). HPWREN data are not intended to be used as a decision-making tool, or as a replacement for such tools. Raw data and weights are not included in Git. Use the download command above.

## References for reused code and models

- ResNet-34 ImageNet weights: torchvision.
- [SmokeyNet (Dewangan et al., 2022)](https://www.mdpi.com/2072-4292/14/4/1007) inspired the tiling and the CNN + LSTM design. These baselines use the team’s own implementation.
