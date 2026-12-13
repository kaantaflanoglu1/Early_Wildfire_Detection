"""Timed pilot only. Never read test pixels or emit final benchmark predictions."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torchvision.models import resnet34, ResNet34_Weights

from early_wildfire_detection.common import device
from early_wildfire_detection.manifest import load_manifest, SHA256
from early_wildfire_detection.pilot_data import PILOT, annotations, pixels, tile_target
from early_wildfire_detection.smokeynet import SmokeyNet, objective

SEED = 17
EPOCHS = 3
BATCH = 8
WARMUP = 3


def sample(df, n):
    # Time-stratified targets per class per camera, including onset and late smoke.
    groups = df.sort_values("timestamp").groupby(["sequence_id", "label"])
    return pd.concat([g.iloc[np.linspace(0, len(g)-1, n).round().astype(int)]
                      for _, g in groups], ignore_index=True)


def pilot_split(df, regions):
    tr = df.query("split == 'train' and has_prev == 1")
    labeled = sorted(tr[tr.path.isin(regions)].sequence_id.unique())
    seqs = [labeled[i] for i in np.linspace(0, len(labeled)-1, 8).round().astype(int)]
    train = sample(tr[tr.sequence_id.isin(seqs)], 4)
    val = sample(df.query("split == 'val' and has_prev == 1"), 3)
    if len(train) != 64 or len(val) != 60 or not train.path.is_unique or not val.path.is_unique:
        raise ValueError("Unexpected pilot split")
    return train, val


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def cache_features(rows, dev):
    net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net = net.eval().to(dev)
    cache, seconds = {}, []
    paths = sorted({p for r in rows for p in (r.prev_path, r.path)})
    sync(dev)
    for path in paths:
        start = time.perf_counter()
        feat = net(pixels(path, False).to(dev))
        cache[path] = feat.cpu().half()
        sync(dev)
        seconds.append(time.perf_counter()-start)
    print(f"Frozen ResNet-34: {len(cache)} JPEGs, {sum(seconds):.2f}s")
    return cache, seconds


def run(plan):
    dev = device()
    full = plan == "A"
    batch = 1 if full else BATCH
    accum = BATCH // batch
    out = PILOT / plan
    out.mkdir(parents=True, exist_ok=True)
    df = load_manifest()
    tr = df.query("split=='train' and has_prev==1")
    regions = annotations(tr)
    train, val = pilot_split(df, regions)
    rows = list(train.itertuples(index=False))
    valid = list(val.itertuples(index=False))
    print(f"{plan} on {dev}: {len(rows)} train, {len(valid)} validation, 0 test")
    print(f"Annotated positives: {len(regions)}/{tr.label.sum()}, pilot {train.path.isin(regions).sum()}/32")
    pd.concat([train, val]).to_csv(out / "pairs.csv", index=False)
    cache, cache_s = ({}, []) if full else cache_features(rows+valid, dev)
    torch.manual_seed(SEED)
    model = SmokeyNet(plan).to(dev)
    if full:
        opt = torch.optim.AdamW([
            {"params": model.cnn.parameters(), "lr": 1e-5},
            {"params": [p for k, p in model.named_parameters() if not k.startswith("cnn.")], "lr": 1e-4}
        ], weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def inputs(group):
        paths = [p for r in group for p in (r.prev_path, r.path)]
        x = torch.stack([pixels(p, True) if full else cache[p].float() for p in paths])
        return x.reshape(len(group), 2, *x.shape[1:]).to(dev)

    train_s, val_s, history, memory = [], [], [], []
    rng = np.random.default_rng(SEED)
    param_count = sum(p.numel() for p in model.parameters())
    print("Trainable parameters", param_count)
    for ep in range(1, EPOCHS + 1):
        order = rng.permutation(len(rows))
        model.train()
        losses, image_losses = [], []
        sync(dev)
        for i in range(0, len(rows), batch):
            start = time.perf_counter()
            group = [rows[k] for k in order[i:i+batch]]
            x = inputs(group)
            y = torch.tensor([r.label for r in group], dtype=torch.float32, device=dev)
            tiles = torch.stack([tile_target(r, regions) for r in group]).to(dev) if full else None
            logits, aux = model(x)
            loss = objective(logits, aux, y, tiles)
            (loss / accum).backward()
            if (i + batch) % BATCH == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            sync(dev)
            train_s.append(time.perf_counter() - start)
            if dev.type == "mps":
                memory.append(torch.mps.driver_allocated_memory())
            losses.append(loss.item())
            image_losses.append(torch.nn.functional.binary_cross_entropy_with_logits(logits.detach(), y).item())
            if (i+batch) % 16 == 0:
                print(f"epoch {ep}, {i+batch}/64 pairs, loss {np.mean(losses):.4f}, {train_s[-1]:.3f}s/step")
        model.eval()
        scores = []
        sync(dev)
        with torch.no_grad():
            for i in range(0, len(valid), batch):
                start = time.perf_counter()
                group = valid[i:i+batch]
                logits, _ = model(inputs(group))
                scores.extend(logits.sigmoid().cpu().tolist())
                sync(dev)
                val_s.append(time.perf_counter() - start)
        ap = average_precision_score(val.label, scores)
        val.assign(score=scores).to_csv(out / f"val_{ep}.csv", index=False)
        history.append(dict(epoch=ep, objective=float(np.mean(losses)), image_bce=float(np.mean(image_losses)), val_ap=float(ap)))
        print(history[-1])
        if ap >= max(h["val_ap"] for h in history):
            torch.save(model.state_dict(), out / "best.pt")
        result = dict(plan=plan, seed=SEED, device=str(dev), torch=torch.__version__,
                      trainable=param_count, manifest=SHA256, batch=batch, accumulation=accum,
                      history=history, warmup=WARMUP, train_s=train_s, val_s=val_s, cache_s=cache_s,
                      max_sampled_driver_bytes=max(memory, default=None),
                      regions=len(regions), pilot_annotated=int(train.path.isin(regions).sum()))
        (out / "timings.json").write_text(json.dumps(result, indent=2))
    print("Measured steps:",len(train_s)-WARMUP,"mean",np.mean(train_s[WARMUP:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", choices=["A", "B"])
    run(parser.parse_args().plan)
