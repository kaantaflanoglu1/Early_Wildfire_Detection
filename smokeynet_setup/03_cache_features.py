import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.common import DATA, FEATURES, GRID_H, GRID_W, IMG_H, IMG_W, RESIZED, RUNS, TILE, device

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class Frames(Dataset):
    def __init__(self, df, save_resized):
        self.df = df.reset_index(drop=True)
        self.save_resized = save_resized

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        out = RESIZED / r.path
        if out.exists():
            im = Image.open(out).convert("RGB")
        else:
            im = Image.open(DATA / r.path).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
            if self.save_resized:
                out.parent.mkdir(parents=True, exist_ok=True)
                im.save(out, quality=92)
        x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255
        x = (x - MEAN) / STD
        tiles = x.unfold(1, TILE, TILE).unfold(2, TILE, TILE)
        tiles = tiles.permute(1, 2, 0, 3, 4).reshape(GRID_H * GRID_W, 3, TILE, TILE)
        return tiles, i


def backbone(pretrained):
    w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet34(weights=w)
    m.fc = torch.nn.Identity()
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-save-resized", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(DATA / "manifest.csv")
    dev = device()
    model = backbone(not args.no_pretrained).to(dev)
    FEATURES.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for seq, g in df.groupby("sequence_id", sort=True):
        dst = FEATURES / f"{seq}.npy"
        if dst.exists():
            continue
        g = g.sort_values("frame_idx")
        feats = np.zeros((len(g), GRID_H * GRID_W, 512), dtype=np.float16)
        loader = DataLoader(Frames(g, not args.no_save_resized), batch_size=args.batch,
                            num_workers=args.workers, persistent_workers=False)
        with torch.no_grad():
            for tiles, idx in loader:
                b = tiles.shape[0]
                f = model(tiles.flatten(0, 1).to(dev)).view(b, GRID_H * GRID_W, 512)
                feats[idx.numpy()] = f.float().cpu().numpy().astype(np.float16)
        np.save(dst, feats)
        print(f"{seq}: {feats.shape}")
    elapsed = time.time() - t_start
    (RUNS / "feature_extraction.json").write_text(json.dumps(
        {"device": str(dev), "seconds": round(elapsed, 1), "frames": int(len(df)),
         "image_size": [IMG_W, IMG_H], "tiles": GRID_H * GRID_W, "pretrained": not args.no_pretrained}, indent=2))
    print(f"done in {elapsed / 60:.1f} min on {dev}")


if __name__ == "__main__":
    main()
