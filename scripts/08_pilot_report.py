"""Extrapolate pilot throughput; estimate preprocessing once across all seeds."""
import argparse
import json
import math

import numpy as np
import pandas as pd

from early_wildfire_detection.manifest import SHA256, load_manifest
from early_wildfire_detection.pilot_data import PILOT


def summarize(stats, counts, epochs, seeds):
    batch = stats["batch"]
    steps = stats["train_s"][stats["warmup"]:]
    if len(steps) < 20 or stats["manifest"] != SHA256 or len(stats["history"]) != 3:
        raise ValueError("Pilot incomplete or manifest mismatch")
    if not np.isfinite(steps).all():
        raise ValueError("Invalid timing samples")
    train_step = np.mean(steps)
    # A partial last batch is counted as one step. Drop the first validation epoch
    # to exclude shape compilation, including the smaller final validation batch.
    nval = math.ceil(60 / batch)
    val_step = np.mean(stats["val_s"][nval:])
    cache = stats["cache_s"]
    setup = np.mean(cache[stats['warmup']:]) * counts["frames"] if cache else 0.
    train = math.ceil(counts["train"] / batch) * train_step
    val = math.ceil(counts["val"] / batch) * val_step
    test = math.ceil(counts["test"] / batch) * val_step
    total = setup + seeds * (epochs * (train + val) + test)
    history = stats["history"]
    return dict(plan=stats["plan"], device=stats["device"], n_steps=len(steps),
                train_step_s=train_step, train_median_s=np.median(steps),
                train_p90_s=np.percentile(steps, 90), train_pair_s=train_step/batch,
                inference_step_s=val_step, cache_frames=len(cache),
                pilot_compute_s=sum(cache)+sum(stats["train_s"])+sum(stats["val_s"]),
                first_bce=history[0]["image_bce"], last_bce=history[-1]["image_bce"],
                last_val_ap=history[-1]["val_ap"], best_val_ap=max(h["val_ap"] for h in history),
                epochs=epochs, seeds=seeds, once_cache_s=setup,
                epoch_train_s=train, epoch_val_s=val, final_test_s=test, overall_s=total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("Expected a positive epoch count")
    df = load_manifest()
    counts = df.groupby("split").has_prev.sum().to_dict()
    counts["frames"] = len(df)
    rows = []
    if (PILOT/"A/pairs.csv").read_bytes() != (PILOT/"B/pairs.csv").read_bytes():
        raise ValueError("Pilot pairs differ")
    for plan in ["A", "B"]:
        stats = json.loads((PILOT / plan / "timings.json").read_text())
        rows.extend(summarize(stats, counts, args.epochs, n) for n in (1, 3))
    results = pd.DataFrame(rows)
    results.to_csv(PILOT / f"projection_{args.epochs}.csv", index=False)
    print(results.T.to_string())


if __name__ == "__main__":
    main()
