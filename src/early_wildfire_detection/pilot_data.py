"""Pinned Argonne annotations from the authors' Multimodal SmokeyNet release."""
import hashlib
import io
import pickle

import numpy as np
import requests
import torch
from PIL import Image, ImageDraw

from .common import DATA, RUNS

PILOT = RUNS / "pilot"
URL = "https://gitlab.nrp-nautilus.io/mhnguyen/smoke-detection-multimodal-smokeynet/-/raw/master/data/metadata.pkl"
DIGEST = "8e7680affd6cc33cb590c5fd7fafdbafc75061ff3432060600b02a2c1418eb1b"


class _Record:
    def __init__(self, *args):
        self.args = args

    def __setstate__(self, state):
        self.state = state


class _Metadata(pickle.Unpickler):
    # Keep serialized NumPy objects inert. No imported globals or constructors.
    def find_class(self, module, name):
        if (module, name) in {("numpy", "dtype"), ("numpy", "ndarray"),
                             ("numpy.core.multiarray", "_reconstruct"),
                             ("numpy.core.multiarray", "scalar")}:
            return _Record
        raise ValueError("Unexpected metadata type")


def annotations(train):
    path = PILOT / "mhnguyen.pkl"
    if not path.is_file():
        response = requests.get(URL, timeout=40)
        response.raise_for_status()
        content = response.content
    else:
        content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != DIGEST:
        raise ValueError("Unexpected label release")
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
    records = _Metadata(io.BytesIO(content)).load()["labels"]
    out = {}
    for r in train.itertuples():
        key = r.path.removeprefix("raw/").removesuffix(".jpg")
        if r.split == "train" and r.label and key in records:
            _, shape, dtype, fortran, buf = records[key].state
            if dtype.args[0] != "i4" or fortran or shape[-1] != 2:
                raise ValueError(key)
            out[r.path] = np.frombuffer(buf, dtype="<i4").reshape(shape)
    return out


def tile_target(r, regions):
    if not r.label:
        return torch.zeros(45)
    if r.path not in regions:
        return torch.full((45,), -1.)
    with Image.open(DATA / r.path) as im:
        w, h = im.size
    mask = Image.new("L", (1856, 1040))
    draw = ImageDraw.Draw(mask)
    coords = regions[r.path]
    polygons = coords.reshape(-1, coords.shape[-2], 2)
    for poly in polygons:
        points = [(round(x * 1856 / w), round(y * 1392 / h) - 352) for x, y in poly]
        if len(points) == 2:
            draw.rectangle(points, fill=1)
        else:
            draw.polygon(points, fill=1)
    tiles = torch.from_numpy(np.array(mask)).unfold(0, 224, 204).unfold(1, 224, 204)
    return (tiles.sum((-2, -1)) > 250).float().flatten()


def pixels(path, full):
    with Image.open(DATA / path) as image:
        im = image.convert("RGB").resize((1856, 1392) if full else (1344, 896), Image.BILINEAR)
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
    if full:
        x = (x[:, 352:] - .5) / .5
        stride = 204
    else:
        x = (x - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
        stride = 224
    grid = x.unfold(1, 224, stride).unfold(2, 224, stride)
    return grid.permute(1, 2, 0, 3, 4).reshape(-1, 3, 224, 224)
