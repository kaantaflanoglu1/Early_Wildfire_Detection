import numpy as np
import pandas as pd


def confusion(y, s, thr):
    p = s >= thr
    tp = int((p & (y == 1)).sum())
    fp = int((p & (y == 0)).sum())
    fn = int((~p & (y == 1)).sum())
    tn = int((~p & (y == 0)).sum())
    return tp, fp, fn, tn


def frame_metrics(y, s, thr):
    tp, fp, fn, tn = confusion(y, s, thr)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "fpr": fpr}


def candidate_thresholds(s):
    u = np.unique(s)
    if len(u) > 400:
        u = np.quantile(s, np.linspace(0, 1, 401))
    return np.unique(np.concatenate([u, [np.inf]]))


def best_f1_threshold(y, s):
    best = None
    for t in candidate_thresholds(s):
        m = frame_metrics(y, s, t)
        key = (m["f1"], -m["fpr"])
        if best is None or key > best[0]:
            best = (key, t)
    return float(best[1])


def fpr_budget_threshold(y, s, budget):
    ok = [t for t in candidate_thresholds(s) if frame_metrics(y, s, t)["fpr"] <= budget]
    return float(min(ok))


def sequence_delays(df, thr):
    out = []
    for seq, g in df.groupby("sequence_id"):
        g = g.sort_values("timestamp")
        t0 = float(np.median(g.t0))
        post = g[(g.offset_s >= 0) & (g.score >= thr)]
        alarm = float(post.timestamp.iloc[0]) if len(post) else np.nan
        pre_alarms = int(((g.offset_s < 0) & (g.score >= thr)).sum())
        out.append({"sequence_id": seq, "event_id": g.event_id.iloc[0], "t0": t0, "alarm_ts": alarm,
                    "delay_min": (alarm - t0) / 60 if not np.isnan(alarm) else np.nan,
                    "pre_onset_alarms": pre_alarms})
    return pd.DataFrame(out)


def event_delays(seq_df):
    out = []
    for ev, g in seq_df.groupby("event_id"):
        onset = g.t0.min()
        alarm = g.alarm_ts.min()
        out.append({"event_id": ev, "delay_min": (alarm - onset) / 60 if not np.isnan(alarm) else np.nan})
    return pd.DataFrame(out)


def delay_summary(ev):
    d = ev.delay_min
    caught = d.dropna()
    return {
        "events": len(ev),
        "missed": int(d.isna().sum()),
        "delay_mean": float(caught.mean()) if len(caught) else np.nan,
        "delay_median": float(caught.median()) if len(caught) else np.nan,
        "within_5min": float((d <= 5).sum() / len(ev)) if len(ev) else np.nan,
    }
