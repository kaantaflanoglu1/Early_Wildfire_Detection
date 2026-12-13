"""Resume the fixed FIgLib download. Never sample sequences or rewrite the split."""
import argparse
import tarfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from early_wildfire_detection.common import BASE_URL, DATA
from early_wildfire_detection.manifest import load_manifest, readable_jpeg


def save_jpeg(path, content):
    if not readable_jpeg(BytesIO(content)):
        raise ValueError(f"Unreadable JPEG: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as tmp:
        part = Path(tmp.name)
        try:
            tmp.write(content)
            tmp.close()
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)


def download_archive(session, sequence, missing):
    url = BASE_URL + "Tar/" + quote(sequence) + ".tgz"
    with TemporaryFile() as tmp:
        with session.get(url, timeout=(15, 90), stream=True) as response:
            response.raise_for_status()
            for chunk in response.iter_content(1024 * 256):
                tmp.write(chunk)
        tmp.seek(0)
        with tarfile.open(fileobj=tmp, mode="r:gz") as archive:
            for member in archive:
                name = Path(member.name).name
                if not member.isfile() or name not in missing:
                    continue
                # Only write to pinned paths. Never extract arbitrary archive entries.
                with archive.extractfile(member) as src:
                    save_jpeg(missing[name], src.read())
                del missing[name]
                if not missing:
                    break


def complete_sequence(item):
    sequence, paths = item
    missing = {p.name: p for p in paths if not readable_jpeg(p)}
    count = len(missing)
    if not missing:
        return sequence, 0, []
    with requests.Session() as session:
        session.headers["User-Agent"] = "cs423-figlib-project/1.0"
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(408, 429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        if count > len(paths) / 2:
            try:
                download_archive(session, sequence, missing)
            except (requests.RequestException, tarfile.TarError, EOFError, ValueError) as exc:
                print(f"{sequence}: {exc}, trying individual JPEGs", flush=True)
        failed = []
        for name, path in missing.items():
            try:
                url = BASE_URL + quote(sequence) + "/" + quote(name)
                with session.get(url, timeout=(15, 60)) as response:
                    response.raise_for_status()
                    save_jpeg(path, response.content)
            except (requests.RequestException, ValueError) as exc:
                failed.append(f"{path}: {exc}")
    return sequence, count - len(failed), failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    df = load_manifest()
    groups = [(seq, [DATA / p for p in g.path]) for seq, g in df.groupby("sequence_id")]
    print(f"team_v1: {len(groups)} sequences, {len(df)} frames", flush=True)
    downloaded, failures = 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (seq, n, errors) in enumerate(pool.map(complete_sequence, groups), 1):
            failures.extend(errors)
            downloaded += n
            print(f"[{i}/{len(groups)}] {seq}: {n} downloaded, {len(errors)} failed", flush=True)
            for error in errors:
                print(error, flush=True)
    print(f"Downloaded {downloaded}, reused {len(df)-downloaded-len(failures)}")
    if failures:
        raise SystemExit(f"{len(failures)} frames missing. Rerun to resume.")


if __name__ == "__main__":
    main()
