import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from early_wildfire_detection import pilot_data
from early_wildfire_detection.manifest import SHA256
from early_wildfire_detection.smokeynet import SmokeyNet, objective

report = importlib.import_module("scripts.08_pilot_report")


class PilotTests(unittest.TestCase):
    def test_grid_and_box(self):
        with TemporaryDirectory() as tmp, patch.object(pilot_data, "DATA", Path(tmp)):
            Image.new("RGB", (1856, 1392)).save(Path(tmp) / "frame.jpg")
            r = SimpleNamespace(path="frame.jpg", label=1)
            self.assertEqual(tuple(pilot_data.pixels(r.path, True).shape), (45, 3, 224, 224))
            self.assertEqual(tuple(pilot_data.pixels(r.path, False).shape), (24, 3, 224, 224))
            # A rectangle falling strictly inside the second row after cropping.
            regions = {r.path: np.array([[40, 600], [120, 700]])}
            targets = pilot_data.tile_target(r, regions)
            self.assertEqual(targets.nonzero().flatten().tolist(), [9])
            self.assertTrue((pilot_data.tile_target(r, {}) == -1).all())
            r.label = 0
            self.assertTrue((pilot_data.tile_target(r, {}) == 0).all())

    def test_unknown_tiles_never_backpropagate(self):
        aux = torch.zeros((2, 45, 3), requires_grad=True)
        logits = torch.zeros(2, requires_grad=True)
        targets = torch.tensor([[-1.] * 45, [0.] * 45])
        objective(logits, aux, torch.tensor([1., 0.]), targets).backward()
        self.assertEqual(aux.grad[0].abs().sum().item(), 0.)
        self.assertGreater(aux.grad[1].abs().sum().item(), 0.)
        self.assertLess(logits.grad[0].item(), 0.)

    def test_both_frames_contribute(self):
        model = SmokeyNet("B")
        x = torch.randn(2, 2, 24, 512, requires_grad=True)
        logits, aux = model(x)
        self.assertIsNone(aux)
        self.assertEqual(tuple(logits.shape), (2,))
        logits.sum().backward()
        self.assertTrue((x.grad.abs().sum((0, 2, 3)) > 0).all())

    def test_cache_once_across_seeds(self):
        stats = dict(batch=8, train_s=[99.] * 3 + [1.] * 21, warmup=3, val_s=[2.] * 24,
                     cache_s=[99.] * 3 + [.1] * 10, manifest=SHA256, device="mps",
                     plan="B", history=[dict(image_bce=1, val_ap=.5)] * 3)
        times = report.summarize(stats, dict(frames=100, train=16, val=8, test=8), 25, 3)
        self.assertAlmostEqual(times["overall_s"], 10 + 3 * (25 * (2 + 2) + 2))
