"""Offline integration checks. No training, network or changes to the team files."""
import importlib
import io
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
from PIL import Image

from early_wildfire_detection import manifest

download = importlib.import_module("scripts.01_download")
split = importlib.import_module("scripts.02_manifest")
evaluate = importlib.import_module("scripts.06_evaluate")


class TeamSplitTests(unittest.TestCase):
    def test_original_split(self):
        split.verify_team_split(False)
        df = manifest.load_manifest()
        self.assertEqual(len(df), 5866)
        self.assertEqual(df.groupby("split").has_prev.sum().to_dict(),
                         {"train": 4079, "val": 779, "test": 829})

    def test_modified_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / "manifest.csv"
            changed.write_bytes(manifest.MANIFEST.read_bytes() + b"\n")
            with patch.object(manifest, "MANIFEST", changed):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    manifest.load_manifest()

    def test_reserved_name_and_path_escape(self):
        for name in ("team_v1", "TEAM_V1", "../team_v1"):
            with self.subTest(name=name), patch.object(sys, "argv", ["02", "--new-split", name]), \
                    redirect_stderr(io.StringIO()), patch.object(split, "scan") as scan:
                with self.assertRaises(SystemExit):
                    split.main()
                scan.assert_not_called()

    def test_predictions_must_cover_exactly_the_fixed_pairs(self):
        df = manifest.load_manifest()
        pairs = df[(df.has_prev == 1) & (df.split != "train")].copy()
        pairs["method"], pairs["seed"], pairs["score"] = "resnet34_lstm", 17, 0.5
        with tempfile.TemporaryDirectory() as tmp, patch.object(evaluate, "RUNS", Path(tmp)):
            path = Path(tmp) / "preds_resnet34_lstm.csv"
            pairs.to_csv(path, index=False)
            self.assertEqual(len(evaluate.load_preds()), 1608)
            for bad in (pairs.iloc[1:], pd.concat([pairs, pairs.iloc[:1]]),
                        pairs.assign(label=1 - pairs.label), pairs.assign(score=float("inf"))):
                bad.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    evaluate.load_preds()


class DownloadTests(unittest.TestCase):
    def test_resume_filters_archive_and_preserves_existing_files(self):
        jpeg = io.BytesIO()
        Image.new("RGB", (10, 10)).save(jpeg, "JPEG")
        content = jpeg.getvalue()
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as tar:
            for name in ("seq/a.jpg", "seq/b.jpg", "seq/extra.jpg", "seq/c.jpg"):
                info = tarfile.TarInfo(name)
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
        with tempfile.TemporaryDirectory() as tmp, patch.object(download.requests, "Session") as session:
            paths = [Path(tmp) / name for name in ("a.jpg", "b.jpg", "c.jpg")]
            paths[0].write_bytes(content + b"existing")
            paths[1].write_bytes(b"broken")
            response = MagicMock()
            response.iter_content.return_value = [archive.getvalue()]
            get = session.return_value.__enter__.return_value.get
            get.return_value.__enter__.return_value = response
            self.assertEqual(download.complete_sequence(("seq", paths)), ("seq", 2, []))
            self.assertEqual(paths[0].read_bytes(), content + b"existing")
            self.assertEqual(set(Path(tmp).iterdir()), set(paths))
            self.assertEqual(download.complete_sequence(("seq", paths)), ("seq", 0, []))
            get.assert_called_once()

    def test_bad_response_never_replaces_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.jpg"
            path.write_bytes(b"original")
            with self.assertRaises(ValueError):
                download.save_jpeg(path, b"not a jpeg")
            self.assertEqual(path.read_bytes(), b"original")
