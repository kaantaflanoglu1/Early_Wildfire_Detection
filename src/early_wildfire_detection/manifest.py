"""Read the exact team_v1 split, without scanning the contents of data/raw."""
import hashlib
from io import BytesIO

import pandas as pd
from PIL import Image

from .common import DATA

SPLIT_DIR = DATA / "splits" / "team_v1"
MANIFEST = SPLIT_DIR / "manifest.csv"
SHA256 = "08699bf8323cd5e7cb7ee7d0d38fa58e01e2d207fbfdee19324ce96e6b46fa6f"


def load_manifest():
    content = MANIFEST.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError(f"team_v1 manifest checksum mismatch: {MANIFEST}")
    return pd.read_csv(BytesIO(content))


def readable_jpeg(source):
    try:
        with Image.open(source) as image:
            if image.format != "JPEG":
                return False
            image.load()
            return True
    except OSError:
        return False
