import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
RESIZED = DATA / "resized"
FEATURES = DATA / "features"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

BASE_URL = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/"
SEQ_RE = re.compile(r"^(\d{8})_(.+)_([^_]+)$")
FILE_RE = re.compile(r"^(\d+)_([+-]\d+)\.jpe?g$", re.IGNORECASE)

IMG_W, IMG_H, TILE = 1344, 896, 224
GRID_W, GRID_H = IMG_W // TILE, IMG_H // TILE
N_TILES = GRID_W * GRID_H
MAX_GAP_S = 90
SEEDS = [17, 42, 73]


def parse_sequence(name):
    m = SEQ_RE.match(name)
    if not m:
        return None
    date, fire, cam = m.groups()
    fire_norm = re.sub(r"[^a-z0-9]", "", fire.lower())
    camera_id = re.sub(r"-(mobo|iqeye|axis)(-[cm])?$|-[cm]$", "", cam.lower())
    return {
        "sequence_id": name,
        "date": date,
        "fire": fire,
        "event_id": f"{date}_{fire_norm}",
        "camera_id": camera_id,
        "chip": cam.lower().rsplit("-", 1)[-1],
    }


def parse_file(name):
    m = FILE_RE.match(name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
