import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch


class TrainingTests(unittest.TestCase):
    def test_team_export_alias_and_duplicate_detection(self):
        evaluate = importlib.import_module("scripts.06_evaluate")
        df = evaluate.load_manifest()
        rows = df[(df.has_prev == 1) & (df.split != "train")].assign(
            score=.5, method="smokeynet", seed=17)
        with TemporaryDirectory() as tmp:
            rows.to_csv(Path(tmp) / "preds_smokeynet.csv", index=False)
            self.assertEqual(set(evaluate.load_preds(Path(tmp)).method), {"smokeynet_24"})
            rows.assign(method="smokeynet_24").to_csv(Path(tmp) / "preds_smokeynet_24.csv", index=False)
            with self.assertRaisesRegex(ValueError, "exactly one prediction"):
                evaluate.load_preds(Path(tmp))

    def test_cache_order_and_pair_alignment(self):
        import pandas as pd
        train = importlib.import_module("scripts.09_train_smokeynet")
        df = pd.DataFrame(dict(
            split=["train"] * 4 + ["test"], sequence_id=["s"] * 4 + ["other"],
            frame_idx=[0, 1, 2, 3, 0], path=["a", "b", "c", "d", "e"],
            prev_path=["", "a", "", "c", ""], has_prev=[0, 1, 0, 1, 0], label=[0, 0, 1, 1, 1]))
        with TemporaryDirectory() as tmp, patch.object(train, "FEATURES", Path(tmp)):
            feat = np.broadcast_to(np.arange(4)[:, None, None], (4, 24, 512)).astype(np.float16)
            np.save(Path(tmp) / "s.npy", feat)
            rows, x, y = train.pairs(df.iloc[::-1], "train")
            self.assertEqual(rows.path.tolist(), ["b", "d"])
            self.assertEqual(x[:, :, 0, 0].tolist(), [[0, 1], [2, 3]])
            self.assertEqual(y.tolist(), [0, 1])
            df.loc[3, "prev_path"] = "a"
            with self.assertRaisesRegex(ValueError, "alignment"):
                train.pairs(df, "train")
            feat[0, 0, 0] = np.nan
            np.save(Path(tmp) / "s.npy", feat)
            with self.assertRaisesRegex(ValueError, "Invalid features"):
                train.pairs(df, "train")

    def test_selection_precedes_test(self):
        train = importlib.import_module("scripts.09_train_smokeynet")
        with TemporaryDirectory() as tmp, patch.object(train, "OUT", Path(tmp)):
            with patch.object(train, "pairs") as loader, self.assertRaises(FileNotFoundError):
                train.score_test(None, torch.device("cpu"))
            loader.assert_not_called()
