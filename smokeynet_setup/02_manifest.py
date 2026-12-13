import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.common import DATA, MAX_GAP_S, RAW, parse_file, parse_sequence


def image_stats(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((256, 256))
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32)
    return hsv[..., 2].mean(), hsv[..., 1].mean()


def scan(verify):
    rows, excluded = [], []
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        meta = parse_sequence(d.name)
        if not meta:
            excluded.append({"sequence_id": d.name, "reason": "unparsable name"})
            continue
        frames = {}
        for f in d.iterdir():
            pf = parse_file(f.name)
            if not pf:
                continue
            if verify:
                try:
                    with Image.open(f) as im:
                        im.verify()
                except Exception:
                    excluded.append({"sequence_id": d.name, "reason": f"corrupt {f.name}"})
                    continue
            ts, off = pf
            if ts not in frames:
                frames[ts] = (f, off)
        if len(frames) < 20:
            excluded.append({"sequence_id": d.name, "reason": f"too few frames ({len(frames)})"})
            continue
        offs = [o for _, o in frames.values()]
        if min(offs) >= 0 or max(offs) < 0:
            excluded.append({"sequence_id": d.name, "reason": "no pre/post smoke frames"})
            continue
        ref = min(frames.values(), key=lambda x: abs(x[1]))[0]
        v, s = image_stats(ref)
        if v < 45:
            excluded.append({"sequence_id": d.name, "reason": f"night (brightness {v:.0f})"})
            continue
        if s < 6:
            excluded.append({"sequence_id": d.name, "reason": f"monochrome (saturation {s:.1f})"})
            continue
        for ts, (f, off) in sorted(frames.items()):
            rows.append({**meta, "path": str(f.relative_to(DATA)), "timestamp": ts, "offset_s": off,
                         "t0": ts - off, "label": int(off >= 0)})
    return pd.DataFrame(rows), pd.DataFrame(excluded)


def components(df):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    seqs = df.drop_duplicates("sequence_id")
    for _, r in seqs.iterrows():
        union("S:" + r.sequence_id, "C:" + r.camera_id)
        union("S:" + r.sequence_id, "E:" + r.event_id)
    return {s: find("S:" + s) for s in seqs.sequence_id}


def assign_splits(df, ratios, seed):
    comp = components(df)
    groups = {}
    for s, c in comp.items():
        groups.setdefault(c, []).append(s)
    order = list(groups.values())
    random.Random(seed).shuffle(order)
    order.sort(key=len, reverse=True)
    total = len(comp)
    target = {k: r * total for k, r in ratios.items()}
    count = {k: 0 for k in ratios}
    split_of = {}
    for g in order:
        k = max(target, key=lambda k: (target[k] - count[k]) / target[k])
        for s in g:
            split_of[s] = k
        count[k] += len(g)
    return split_of, len(groups)


def add_pairs(df):
    df = df.sort_values(["sequence_id", "timestamp"]).reset_index(drop=True)
    prev_idx = df.groupby("sequence_id").cumcount()
    df["frame_idx"] = prev_idx
    gap = df.groupby("sequence_id")["timestamp"].diff()
    df["gap_s"] = gap
    df["has_prev"] = (gap.notna() & (gap <= MAX_GAP_S)).astype(int)
    df["prev_path"] = df.groupby("sequence_id")["path"].shift(1).where(df.has_prev == 1, "")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    df, excluded = scan(args.verify)
    split_of, n_groups = assign_splits(df, {"train": 0.70, "val": 0.15, "test": 0.15}, args.seed)
    df["split"] = df.sequence_id.map(split_of)
    df = add_pairs(df)

    checks = []
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        for key in ["camera_id", "event_id"]:
            inter = set(df[df.split == a][key]) & set(df[df.split == b][key])
            checks.append({"pair": f"{a}-{b}", "key": key, "overlap": len(inter)})
    checks = pd.DataFrame(checks)
    assert checks.overlap.sum() == 0, checks

    summary = df.groupby("split").agg(
        sequences=("sequence_id", "nunique"), cameras=("camera_id", "nunique"),
        events=("event_id", "nunique"), frames=("path", "size"),
        positive=("label", "sum"), evaluable_pairs=("has_prev", "sum"),
    ).reindex(["train", "val", "test"])
    summary["negative"] = summary.frames - summary.positive
    summary["seq_share"] = (summary.sequences / summary.sequences.sum()).round(3)

    df.to_csv(DATA / "manifest.csv", index=False)
    summary.to_csv(DATA / "split_summary.csv")
    checks.to_csv(DATA / "leakage_checks.csv", index=False)
    excluded.to_csv(DATA / "excluded.csv", index=False)
    print(summary.to_string())
    print(f"\nlinked groups: {n_groups}, excluded entries: {len(excluded)}, dropped pairs (gap>{MAX_GAP_S}s or first frame): {int((df.has_prev == 0).sum())}")
    print(checks.to_string(index=False))


if __name__ == "__main__":
    main()
