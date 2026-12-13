"""Plan B on the fixed team split. Fit on train/val and score held-out test separately."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from early_wildfire_detection.common import FEATURES, RUNS, SEEDS, device
from early_wildfire_detection.manifest import SHA256, load_manifest
from early_wildfire_detection.metrics import best_f1_threshold, fpr_budget_threshold
from early_wildfire_detection.smokeynet import SmokeyNet

METHOD = "smokeynet_24"
OUT = RUNS / METHOD
CONFIG = dict(batch=64, epochs=40, patience=6, lr=0.0003, weight_decay=0.0001)


def pairs(df, split, sequences=None):
    part = df[df.split == split]
    if sequences is not None:
        part = part[part.sequence_id.isin(sequences)]
    blocks, rows = [], []
    for seq, g in part.groupby("sequence_id", sort=False):
        g = g.sort_values("frame_idx")
        feat = np.load(FEATURES / f"{seq}.npy", allow_pickle=False)
        if feat.shape != (len(g), 24, 512) or not np.isfinite(feat).all():
            raise ValueError(f"Invalid features: {seq}")
        keep = g[g.has_prev == 1]
        if keep.empty:
            continue
        idx = keep.frame_idx.to_numpy()
        if not (idx > 0).all() or not np.array_equal(g.path.to_numpy()[idx - 1], keep.prev_path):
            raise ValueError(f"Incorrect temporal alignment: {seq}")
        rows.append(keep)
        blocks.append(feat[np.stack([idx - 1, idx], axis=1)])
    meta = pd.concat(rows, ignore_index=True)
    return meta, torch.from_numpy(np.concatenate(blocks)).float(), torch.tensor(meta.label.values, dtype=torch.float32)


def update(model, opt, x, y, weight):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = F.binary_cross_entropy_with_logits(model(x)[0], y, pos_weight=weight)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.detach()


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(b)[0].sigmoid() for b in x.split(128)]).cpu().numpy()


def check_learning(df, dev):
    seqs = df[df.split == "train"].sequence_id.unique()[:4]
    meta, x, y = pairs(df, "train", seqs)
    ids = meta.groupby(["sequence_id", "label"]).sample(n=4, random_state=17).index.to_numpy(copy=True)
    x, y = x[ids].to(dev), y[ids].to(dev)
    torch.manual_seed(17)
    model = SmokeyNet("B").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    hist = []
    for step in range(1, 201):
        loss = update(model, opt, x, y, None)
        if step == 1 or step % 10 == 0:
            scores = predict(model, x)
            acc = float(((scores >= .5) == y.cpu().numpy()).mean())
            hist.append(dict(step=step, loss=loss.item(), accuracy=acc,
                             minimum=float(scores.min()), maximum=float(scores.max())))
            print(hist[-1])
            if acc == 1 and loss.item() < .1:
                break
    pd.DataFrame(hist).to_csv(OUT / "learning_check.csv", index=False)
    if hist[-1]["accuracy"] < .95 or hist[-1]["loss"] >= .2:
        raise RuntimeError("Training-only check failed. Inspect before continuing.")


def thresholds(labels, scores):
    # Use the same precision as a round trip through the shared prediction CSV.
    s = np.asarray(scores, dtype=np.float64)
    return {"best_f1": best_f1_threshold(labels, s),
            "fpr5": fpr_budget_threshold(labels, s, .05)}


def fit(seed, train, val, dev):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = SmokeyNet("B").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    x, y = train
    va, xv = val
    weight = (len(y) - y.sum()) / y.sum()
    best, best_ep, history = -1., 0, []
    start = time.perf_counter()
    path = OUT / f"seed{seed}.pt"
    for epoch in range(1, CONFIG["epochs"] + 1):
        total = torch.zeros((), device=dev)
        for ids in torch.randperm(len(y), generator=rng).split(CONFIG["batch"]):
            ids = ids.to(dev)
            xb = x.index_select(0, ids)
            # Same left/right tile permutation in the past and present frames.
            flip = torch.rand((len(ids), 1, 1, 1), generator=rng).to(dev) < .5
            mirrored = xb.view(len(ids), 2, 4, 6, 512).flip(3).reshape_as(xb)
            xb = torch.where(flip, mirrored, xb)
            total += update(model, opt, xb, y.index_select(0, ids), weight) * len(ids)
        scores = predict(model, xv)
        ap = float(average_precision_score(va.label, scores))
        history.append(dict(epoch=epoch, train_loss=total.item()/len(y), val_ap=ap))
        if ap > best:
            best, best_ep = ap, epoch
            torch.save(model.state_dict(), path)
        print(f"seed {seed} epoch {epoch}: loss {history[-1]['train_loss']:.4f}, val AP {ap:.4f}")
        if epoch - best_ep >= CONFIG["patience"]:
            break
    pd.DataFrame(history).to_csv(OUT / f"history_{seed}.csv", index=False)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=dev))
    scores = predict(model, xv).astype(np.float64)
    va.assign(method=METHOD, seed=seed, score=scores).to_csv(OUT / f"val_{seed}.csv", index=False)
    result = dict(seed=seed, epochs=epoch, best_epoch=best_ep, val_ap=best,
                  thresholds=thresholds(va.label.values, scores), seconds=time.perf_counter()-start)
    print(result)
    return result


def plot_training(records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), constrained_layout=True)
    for record, color in zip(records, ("#00786b", "#385aa5", "#c55b20")):
        seed = record["seed"]
        h = pd.read_csv(OUT / f"history_{seed}.csv")
        for ax, metric in zip(axes, ("train_loss", "val_ap")):
            ax.plot(h.epoch, h[metric], color=color, label=f"Seed {seed}", linewidth=2)
        axes[1].scatter(record["best_epoch"], record["val_ap"], color=color,
                        edgecolor="white", s=65, zorder=3)
    for ax, title in zip(axes, ("Training loss (weighted BCE)", "Validation average precision")):
        ax.set_title(title, loc="left")
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    axes[1].set_ylim(0, 1.02)
    fig.savefig(OUT / "training.png", dpi=180)
    plt.close(fig)


def train_all(df, dev):
    info = json.loads((RUNS / "feature_extraction.json").read_text())
    if (info.get("manifest") != SHA256 or not info["pretrained"] or info["tiles"] != 24
            or info["image_size"] != [1344, 896]):
        raise ValueError("Plan B requires pretrained 24-tile team_v1 features")
    _, xt, yt = pairs(df, "train")
    va, xv, _ = pairs(df, "val")
    train = xt.to(dev), yt.to(dev)
    val = va, xv.to(dev)
    records = [fit(seed, train, val, dev) for seed in SEEDS]
    log = dict(manifest=SHA256, config=CONFIG, device=str(dev), torch=torch.__version__, runs=records)
    (OUT / "selection.json").write_text(json.dumps(log, indent=2))
    plot_training(records)


def score_test(df, dev):
    log = json.loads((OUT / "selection.json").read_text())
    if log["manifest"] != SHA256 or [r["seed"] for r in log["runs"]] != SEEDS:
        raise ValueError("Expected all three selected team_v1 checkpoints")
    va, xv, _ = pairs(df, "val")
    test, xt, _ = pairs(df, "test")
    model = SmokeyNet("B").to(dev)
    outputs = []
    for record in log["runs"]:
        seed = record["seed"]
        weights = torch.load(OUT / f"seed{seed}.pt", map_location=dev, weights_only=True)
        model.load_state_dict(weights)
        saved = pd.read_csv(OUT / f"val_{seed}.csv", converters={"score": float})
        if not saved.path.equals(va.path) or thresholds(va.label.values, saved.score.values) != record["thresholds"]:
            raise ValueError("Validation set or thresholds changed")
        np.testing.assert_allclose(predict(model, xv.to(dev)), saved.score, atol=1e-5)
        outputs.append(saved)
        outputs.append(test.assign(method=METHOD, seed=seed, score=predict(model, xt.to(dev)).astype(np.float64)))
    dst = RUNS / f"preds_{METHOD}.csv"
    pd.concat(outputs, ignore_index=True).to_csv(dst, index=False)
    print(f"Wrote {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "train", "test"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data, dev = load_manifest(), device()
    print(f"{METHOD}: {args.stage} on {dev}")
    {"check": check_learning, "train": train_all, "test": score_test}[args.stage](data, dev)
