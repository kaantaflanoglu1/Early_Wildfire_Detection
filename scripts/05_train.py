import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

from early_wildfire_detection.manifest import load_manifest
from early_wildfire_detection.common import FEATURES, GRID_H, GRID_W, RUNS, SEEDS


class Pairs(Dataset):
    def __init__(self, df, feats, flip):
        self.df = df.reset_index(drop=True)
        self.feats = feats
        self.flip = flip

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        f = self.feats[r.sequence_id]
        cur = torch.from_numpy(f[r.frame_idx].astype(np.float32))
        prev = torch.from_numpy(f[r.frame_idx - 1].astype(np.float32))
        if self.flip and random.random() < 0.5:
            cur = cur.view(GRID_H, GRID_W, -1).flip(1).reshape(GRID_H * GRID_W, -1)
            prev = prev.view(GRID_H, GRID_W, -1).flip(1).reshape(GRID_H * GRID_W, -1)
        return cur, prev, torch.tensor(float(r.label))


class SmokeNet(nn.Module):
    def __init__(self, temporal, dim=128):
        super().__init__()
        self.temporal = temporal
        self.proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, dim), nn.GELU(), nn.Dropout(0.2))
        self.lstm = nn.LSTM(dim, dim, batch_first=True)
        self.att = nn.Sequential(nn.Linear(dim, 64), nn.Tanh(), nn.Linear(64, 1))
        self.cls = nn.Linear(dim, 1)

    def forward(self, cur, prev):
        b, t, _ = cur.shape
        h = self.proj(cur)
        steps = [self.proj(prev), h] if self.temporal else [h]
        seq = torch.stack(steps, dim=2).reshape(b * t, len(steps), -1)
        _, (hn, _) = self.lstm(seq)
        z = hn[-1].view(b, t, -1)
        a = torch.softmax(self.att(z), dim=1)
        return self.cls((a * z).sum(1)).squeeze(-1), a.squeeze(-1)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def predict(model, loader, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for cur, prev, _ in loader:
            out.append(torch.sigmoid(model(cur.to(dev), prev.to(dev))[0]).cpu())
    return torch.cat(out).numpy()


def train_one(name, temporal, seed, data, feats, args, dev):
    set_seed(seed)
    tr, va, te = (data[data.split == s] for s in ["train", "val", "test"])
    g = torch.Generator().manual_seed(seed)
    tl = DataLoader(Pairs(tr, feats, True), batch_size=args.batch, shuffle=True, generator=g)
    vl = DataLoader(Pairs(va, feats, False), batch_size=256)
    model = SmokeNet(temporal).to(dev)
    pos = tr.label.sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr) - pos) / max(pos, 1), device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best, best_state, wait, history = -1, None, 0, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for cur, prev, y in tl:
            cur, prev, y = cur.to(dev), prev.to(dev), y.to(dev)
            loss = loss_fn(model(cur, prev)[0], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        val_ap = average_precision_score(va.label.values, predict(model, vl, dev))
        history.append({"epoch": ep, "train_loss": total / len(tr), "val_ap": val_ap})
        if val_ap > best:
            best, wait = val_ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(best_state)
    seconds = time.time() - t0
    preds = []
    for part in (va, te):
        p = part.copy()
        p["score"] = predict(model, DataLoader(Pairs(part, feats, False), batch_size=256), dev)
        preds.append(p)
    out = pd.concat(preds)
    out["method"], out["seed"] = name, seed
    torch.save(best_state, RUNS / f"{name}_seed{seed}.pt")
    pd.DataFrame(history).to_csv(RUNS / f"history_{name}_seed{seed}.csv", index=False)
    print(f"{name} seed {seed}: best val AP {best:.3f}, epochs {len(history)}, {seconds:.0f}s")
    return out, {"method": name, "seed": seed, "val_ap": best, "epochs": len(history), "seconds": round(seconds, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=["resnet34_single", "resnet34_lstm"],
                    default=["resnet34_single", "resnet34_lstm"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    df = load_manifest()
    data = df[df.has_prev == 1].reset_index(drop=True)
    feats = {s: np.load(FEATURES / f"{s}.npy") for s in data.sequence_id.unique()}
    RUNS.mkdir(exist_ok=True)
    log = []
    for name in args.models:
        temporal = name.endswith("lstm")
        preds = []
        for seed in args.seeds:
            p, info = train_one(name, temporal, seed, data, feats, args, dev)
            preds.append(p)
            log.append(info)
        pd.concat(preds).to_csv(RUNS / f"preds_{name}.csv", index=False)
    log_path = RUNS / "train_log.json"
    old = json.loads(log_path.read_text()) if log_path.exists() else []
    keys = {(e["method"], e["seed"]) for e in log}
    log_path.write_text(json.dumps([e for e in old if (e["method"], e["seed"]) not in keys] + log, indent=2))


if __name__ == "__main__":
    main()
