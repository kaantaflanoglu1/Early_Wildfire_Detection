import argparse
import json
import time

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from early_wildfire_detection.manifest import SHA256, load_manifest
from early_wildfire_detection.common import DATA, FEATURES, GRID_H, GRID_W, IMG_H, IMG_W, RESIZED, RUNS, TILE, device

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

    df = load_manifest()
    dev = device()
    model = backbone(not args.no_pretrained).to(dev)
    FEATURES.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    # Keep one loader alive across sequences. Write each sequence atomically
    # as soon as the last frame in its contiguous range has been processed.
    pending = df[~df.sequence_id.isin(p.stem for p in FEATURES.glob("*.npy"))]
    pending = pending.sort_values(["split", "sequence_id", "frame_idx"],
                                  key=lambda x: x.map({"train": 0, "val": 1, "test": 2})
                                  if x.name == "split" else x).reset_index(drop=True)
    groups = iter(pending.groupby("sequence_id", sort=False))
    current = next(groups, None)
    feats = np.empty((len(pending), GRID_H * GRID_W, 512), dtype=np.float16)
    loader = DataLoader(Frames(pending, not args.no_save_resized), batch_size=args.batch,
                        num_workers=args.workers)
    with torch.no_grad():
        for tiles, idx in loader:
            f = model(tiles.flatten(0, 1).to(dev)).view(len(idx), GRID_H * GRID_W, 512)
            feats[idx.numpy()] = f.float().cpu().numpy().astype(np.float16)
            while current is not None and current[1].index[-1] <= idx[-1].item():
                seq, g = current
                dst = FEATURES / f"{seq}.npy"
                tmp = dst.with_suffix(".part")
                with tmp.open("wb") as handle:
                    np.save(handle, feats[g.index])
                tmp.replace(dst)
                print(f"{seq}: {g.index[-1]+1}/{len(pending)} frames", flush=True)
                current = next(groups, None)
    if pending.empty:
        print("All feature files already exist.")
        return
    elapsed = time.time() - t_start
    (RUNS / "feature_extraction.json").write_text(json.dumps(
        {"device": str(dev), "seconds": round(elapsed, 1), "frames": len(pending), "manifest": SHA256,
         "batch": args.batch, "workers": args.workers,
         "image_size": [IMG_W, IMG_H], "tiles": GRID_H * GRID_W, "pretrained": not args.no_pretrained}, indent=2))
    print(f"done in {elapsed / 60:.1f} min on {dev}")


if __name__ == "__main__":
    main()
