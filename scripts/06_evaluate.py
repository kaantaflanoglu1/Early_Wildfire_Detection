import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from early_wildfire_detection.manifest import load_manifest
from early_wildfire_detection.common import DATA, RESIZED, RESULTS, RUNS
from early_wildfire_detection.metrics import (best_f1_threshold, delay_summary, event_delays, fpr_budget_threshold,
                         frame_metrics, sequence_delays)

NAMES = {"opencv": "OpenCV baseline", "resnet34_single": "ResNet-34 (single frame)",
         "resnet34_lstm": "ResNet-34 + LSTM (temporal)",
         "smokeynet_24": "SmokeyNet adaptation (24 tiles)"}
COLORS = {"opencv": "#8a8a8a", "resnet34_single": "#3b6fb6", "resnet34_lstm": "#d1603d",
          "smokeynet_24": "#00786b"}
METRICS = ["precision", "recall", "f1", "fpr", "delay_mean", "delay_median", "within_5min", "missed"]


def load_preds(directory=None):
    directory = RUNS if directory is None else directory
    files = sorted(directory.glob("preds_*.csv"))
    if not files:
        raise FileNotFoundError(f"No preds_*.csv files in {directory}")
    manifest = load_manifest()
    expected = manifest[manifest.split.isin(["val", "test"]) & (manifest.has_prev == 1)]
    expected = expected.set_index("path").sort_index()
    df = pd.concat([pd.read_csv(f, converters={"score": float}) for f in files], ignore_index=True)
    missing = (set(manifest.columns) | {"method", "seed", "score"}) - set(df.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if df.empty or df[["method", "seed", "path"]].isna().any().any():
        raise ValueError("Missing prediction keys")
    # The shared CSV uses the team's shorter name for the same 24-tile run.
    df["method"] = df.method.replace({"smokeynet": "smokeynet_24"})
    for (m, s), g in df.groupby(["method", "seed"]):
        if m not in NAMES:
            raise ValueError(f"Unknown method: {m}")
        actual = g.set_index("path").sort_index()
        if not actual.index.equals(expected.index):
            raise ValueError(f"{m} seed {s}: expected exactly one prediction per team_v1 validation/test pair")
        for field in expected.columns:
            if not actual[field].equals(expected[field]):
                raise ValueError(f"{m} seed {s}: team_v1 mismatch in {field}")
        if not np.isfinite(g.score).all():
            raise ValueError(f"{m} seed {s}: invalid score")
    return df


def evaluate(df, budget):
    rows, seq_tables = [], {}
    for (m, s), g in df.groupby(["method", "seed"]):
        va, te = g[g.split == "val"], g[g.split == "test"]
        thresholds = {"best_f1": best_f1_threshold(va.label.values, va.score.values),
                      f"fpr{int(budget * 100)}": fpr_budget_threshold(va.label.values, va.score.values, budget)}
        for op, thr in thresholds.items():
            fm = frame_metrics(te.label.values, te.score.values, thr)
            sd = sequence_delays(te, thr)
            ds = delay_summary(event_delays(sd))
            rows.append({"method": m, "seed": s, "operating_point": op, "threshold": thr, **fm, **ds})
            seq_tables[(m, s, op)] = sd
    return pd.DataFrame(rows), seq_tables


def aggregate(per_seed):
    out = []
    for (m, op), g in per_seed.groupby(["method", "operating_point"]):
        r = {"method": NAMES.get(m, m), "operating_point": op, "runs": len(g)}
        for k in METRICS:
            r[k] = f"{g[k].mean():.3f}" if len(g) == 1 else f"{g[k].mean():.3f} ± {g[k].std(ddof=1):.3f}"
        out.append(r)
    return pd.DataFrame(out)


def plot_timeline(df, thresholds, seq, path):
    methods = [m for m in NAMES if m in df.method.unique()]
    fig, axes = plt.subplots(len(methods), 1, figsize=(8, 2.1 * len(methods)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        g = df[(df.method == m) & (df.sequence_id == seq)]
        seed = sorted(g.seed.unique())[0]
        g = g[g.seed == seed].sort_values("offset_s")
        thr = thresholds[(m, seed)]
        x = g.offset_s / 60
        ax.plot(x, g.score, color=COLORS[m], lw=1.8)
        ax.axhline(thr, ls="--", color="black", lw=0.8)
        ax.axvline(0, color="#2a9d4b", lw=1.2)
        alarms = g[g.score >= thr]
        ax.scatter(alarms.offset_s / 60, alarms.score, s=14, color="black", zorder=3)
        ax.set_ylabel("score")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_title(NAMES[m], fontsize=10, loc="left")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel("minutes relative to first visible smoke (green line)")
    fig.suptitle(seq, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_delay_curve(seq_tables, path, op):
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.arange(0, 41)
    for m in NAMES:
        curves = []
        for (mm, s, o), sd in seq_tables.items():
            if mm == m and o == op:
                ev = event_delays(sd).delay_min
                curves.append([(ev <= x).mean() for x in xs])
        if curves:
            c = np.array(curves)
            ax.plot(xs, c.mean(0), color=COLORS[m], label=NAMES[m], lw=2)
            if len(c) > 1:
                ax.fill_between(xs, c.min(0), c.max(0), color=COLORS[m], alpha=0.15)
    ax.set_xlabel("minutes after first visible smoke")
    ax.set_ylabel("share of test fires detected")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def img(path):
    p = RESIZED / path
    return Image.open(p if p.exists() else DATA / path).convert("RGB")


def error_gallery(df, thresholds, method, path, k=3):
    g = df[(df.method == method) & (df.split == "test")]
    seed = sorted(g.seed.unique())[0]
    g = g[g.seed == seed]
    thr = thresholds[(method, seed)]
    fp = g[(g.label == 0) & (g.score >= thr)].sort_values("score", ascending=False).drop_duplicates("sequence_id").head(k)
    fn = g[(g.label == 1) & (g.offset_s <= 600) & (g.score < thr)].sort_values("score").drop_duplicates("sequence_id").head(k)
    tp = g[(g.label == 1) & (g.offset_s <= 300) & (g.score >= thr)].sort_values("offset_s").drop_duplicates("sequence_id").head(k)
    rows = [("False alarm", fp), ("Missed early smoke", fn), ("Early detection", tp)]
    fig, axes = plt.subplots(3, k, figsize=(4 * k, 8.5))
    for i, (title, sel) in enumerate(rows):
        for j in range(k):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(sel):
                r = sel.iloc[j]
                ax.imshow(img(r.path))
                ax.set_title(f"{title}\n{r.sequence_id[:34]}\nt={r.offset_s / 60:+.0f} min, score={r.score:.2f}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    pd.concat([s.assign(kind=t) for t, s in rows]).to_csv(path.with_suffix(".csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--timeline", default=None)
    ap.add_argument("--predictions-dir", type=Path, default=RUNS)
    ap.add_argument("--metrics-only", action="store_true", help="Skip figures and JPEG loading")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    df = load_preds(args.predictions_dir)
    per_seed, seq_tables = evaluate(df, args.budget)
    per_seed.to_csv(RESULTS / "results_per_seed.csv", index=False)
    pd.concat([
        event_delays(table).assign(method=method, seed=seed, operating_point=op)
        for (method, seed, op), table in seq_tables.items()
    ], ignore_index=True).to_csv(RESULTS / "event_delays.csv", index=False)
    table = aggregate(per_seed)
    table.to_csv(RESULTS / "results_table.csv", index=False)
    md = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in table.itertuples(index=False)]
    (RESULTS / "results_table.md").write_text("\n".join(md))
    print(table.to_string(index=False))
    if args.metrics_only:
        return

    thr_f1 = {(r.method, r.seed): r.threshold for r in per_seed[per_seed.operating_point == "best_f1"].itertuples()}
    test = df[df.split == "test"]
    seq = args.timeline
    if seq is None:
        lstm = per_seed.query("method == 'resnet34_lstm' and operating_point == 'best_f1'")
        cands = test.groupby("sequence_id").size().sort_values(ascending=False).index
        seq = cands[0]
        if len(lstm):
            sd = seq_tables[("resnet34_lstm", lstm.seed.iloc[0], "best_f1")].dropna(subset=["delay_min"])
            if len(sd):
                seq = sd.sort_values("delay_min").sequence_id.iloc[len(sd) // 2]
    plot_timeline(test, thr_f1, seq, RESULTS / "fig_timeline.png")
    plot_delay_curve(seq_tables, RESULTS / "fig_detection_curve.png", "best_f1")
    for m in df.method.unique():
        if m != "opencv":
            error_gallery(df, thr_f1, m, RESULTS / f"fig_errors_{m}.png")
    if "opencv" in df.method.unique():
        error_gallery(df, thr_f1, "opencv", RESULTS / "fig_errors_opencv.png")
    print(f"\nfigures and tables saved to {RESULTS}")


if __name__ == "__main__":
    main()
