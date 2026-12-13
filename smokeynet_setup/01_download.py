import argparse
import random
import re
import shutil
import sys
import tarfile
import time
import urllib.request
from urllib.parse import quote, unquote
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.common import BASE_URL, DATA, RAW, parse_file, parse_sequence

HREF = re.compile(r'href="([^"]+)"', re.IGNORECASE)


def get(url, attempts=4):
    for i in range(attempts):
        try:
            time.sleep(0.3)
            req = urllib.request.Request(url, headers={"User-Agent": "cs423-student-project"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(5 * (i + 1))


def links(url):
    html = unquote(get(url).decode("utf-8", "ignore"))
    return [h.rstrip("/").split("/")[-1] for h in HREF.findall(html) if not h.startswith(("?", "#"))]


SEQ_TOKEN = re.compile(r"(\d{8}_[A-Za-z0-9._\-]+?_[a-z0-9]+(?:-[a-z0-9]+)+)")


def list_sequences():
    names = set()
    for url in [BASE_URL + "index.html", BASE_URL]:
        try:
            html = unquote(get(url).decode("utf-8", "ignore"))
        except Exception:
            continue
        for tok in SEQ_TOKEN.findall(html):
            tok = re.sub(r"\.(tgz|tar\.gz|tar|mp4|html)$", "", tok)
            if parse_sequence(tok):
                names.add(tok)
        if names:
            break
        (DATA / "index_debug.html").write_text(html[:20000])
    return sorted(names)


def select(names, n, seed):
    color = [s for s in names if parse_sequence(s)["chip"] != "m"]
    rng = random.Random(seed)
    by_cam = defaultdict(list)
    for s in color:
        by_cam[parse_sequence(s)["camera_id"]].append(s)
    for v in by_cam.values():
        rng.shuffle(v)
    cams = list(by_cam)
    rng.shuffle(cams)
    out = []
    while len(out) < n and any(by_cam.values()):
        for c in cams:
            if by_cam[c] and len(out) < n:
                out.append(by_cam[c].pop())
    return sorted(out)


def flatten_jpgs(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.rglob("*"):
        if p.is_file() and parse_file(p.name):
            shutil.move(str(p), dst / p.name)


def download_tar(seq, tar_links, tmp):
    cand = [h for h in tar_links if seq in h and h.lower().endswith((".tgz", ".tar.gz", ".tar"))]
    if not cand:
        return False
    tgz = tmp / Path(cand[0]).name
    tgz.write_bytes(get(BASE_URL + "Tar/" + quote(Path(cand[0]).name)))
    out = tmp / (seq + "_x")
    with tarfile.open(tgz) as tf:
        tf.extractall(out, filter="data")
    flatten_jpgs(out, RAW / seq)
    shutil.rmtree(out, ignore_errors=True)
    tgz.unlink()
    return True


def download_files(seq):
    dst = RAW / seq
    dst.mkdir(parents=True, exist_ok=True)
    html = unquote(get(BASE_URL + seq + "/index.html").decode("utf-8", "ignore"))
    for name in sorted(set(re.findall(r"\d{10}_[+-]\d{5}\.jpg", html))):
        if not (dst / name).exists():
            data = get(BASE_URL + seq + "/" + quote(name))
            if data[:2] == b"\xff\xd8":
                (dst / name).write_bytes(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    names = list_sequences()
    (DATA / "all_sequences.txt").write_text("\n".join(names))
    chosen = select(names, args.n, args.seed)
    (DATA / "selected_sequences.txt").write_text("\n".join(chosen))
    print(f"{len(names)} sequences listed, {len(chosen)} selected")
    if args.list_only:
        return

    try:
        tar_links = links(BASE_URL + "Tar/")
    except Exception:
        tar_links = []
    tmp = DATA / "tmp"
    tmp.mkdir(exist_ok=True)
    for i, seq in enumerate(chosen, 1):
        if (RAW / seq).exists() and any((RAW / seq).iterdir()):
            continue
        try:
            if not download_tar(seq, tar_links, tmp):
                download_files(seq)
            print(f"[{i}/{len(chosen)}] {seq}: {len(list((RAW / seq).glob('*')))} images")
        except Exception as e:
            print(f"[{i}/{len(chosen)}] {seq}: FAILED {e}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
