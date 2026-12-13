import argparse
import itertools
import json
import time

import cv2
import numpy as np
import pandas as pd

from early_wildfire_detection.manifest import load_manifest
from early_wildfire_detection.common import DATA, RESIZED, RUNS
from early_wildfire_detection.metrics import best_f1_threshold, frame_metrics

SCALE = 0.5
GRID = {"diff_t": [6, 10, 16, 24], "sat_max": [50, 80, 110], "v_min": [90, 130]}
K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
K_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def load(path):
    p = RESIZED / path
    im = cv2.imread(str(p if p.exists() else DATA / path))
    h, w = im.shape[:2]
    return cv2.resize(im, (int(w * SCALE), int(h * SCALE)), interpolation=cv2.INTER_AREA)


def prepare(prev_bgr, cur_bgr):
    g1 = cv2.GaussianBlur(cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    g2 = cv2.GaussianBlur(cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    diff = cv2.absdiff(g2, g1)
    hsv = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2HSV)
    return diff, hsv[..., 1], hsv[..., 2]


def smoke_mask(diff, sat, val, p):
    motion = diff > p["diff_t"]
    color = (sat < p["sat_max"]) & (val > p["v_min"]) & (val < 250)
    m = (motion & color).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K_OPEN)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, K_CLOSE)


def score_of(mask):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return 0.0
    return float(stats[1:, cv2.CC_STAT_AREA].max()) / mask.size * 100


def run(df, params_list):
    scores = np.zeros((len(df), len(params_list)), dtype=np.float32)
    for i, r in enumerate(df.itertuples()):
        diff, sat, val = prepare(load(r.prev_path), load(r.path))
        for j, p in enumerate(params_list):
            scores[i, j] = score_of(smoke_mask(diff, sat, val, p))
    return scores


def main():
    argparse.ArgumentParser(description="Tune OpenCV on validation and score test frames.").parse_args()
    df = load_manifest()
    df = df[(df.has_prev == 1) & df.split.isin(["val", "test"])].reset_index(drop=True)
    params_list = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]

    t0 = time.time()
    val = df[df.split == "val"].reset_index(drop=True)
    vs = run(val, params_list)
    tuning = []
    for j, p in enumerate(params_list):
        thr = best_f1_threshold(val.label.values, vs[:, j])
        tuning.append({**p, "threshold": thr, **frame_metrics(val.label.values, vs[:, j], thr)})
    tuning = pd.DataFrame(tuning).sort_values(["f1", "fpr"], ascending=[False, True])
    best = {k: tuning.iloc[0][k].item() for k in GRID}
    print("best on validation:", best, f"F1={tuning.iloc[0].f1:.3f}")

    test = df[df.split == "test"].reset_index(drop=True)
    ts = run(test, [best])[:, 0]
    j = params_list.index({k: type(GRID[k][0])(best[k]) for k in GRID})
    val["score"], test["score"] = vs[:, j], ts
    out = pd.concat([val, test])
    out["method"], out["seed"] = "opencv", 0
    RUNS.mkdir(exist_ok=True)
    out.to_csv(RUNS / "preds_opencv.csv", index=False)
    tuning.to_csv(RUNS / "opencv_tuning.csv", index=False)
    (RUNS / "opencv_params.json").write_text(json.dumps({**best, "scale": SCALE, "seconds": round(time.time() - t0, 1)}, indent=2))


if __name__ == "__main__":
    main()
