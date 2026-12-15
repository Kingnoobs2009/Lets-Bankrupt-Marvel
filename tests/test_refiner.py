"""Refiner inference, explicit consent, integrity and shot-isolation checks."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmark.refiner_quality import _check_training
from neural.sr_backend import create_backend
from neural.video_pipeline import restore_stream


class RefinerSafetyTests(unittest.TestCase):
    def test_explicit_opt_in_before_opening_weights(self):
        for value in (False, None, "true", 1):
            with self.assertRaisesRegex(ValueError, "allow-unvalidated"):
                create_backend("refiner-x2", "missing.pt", allow_unvalidated=value)

    def test_benchmark_rejects_reused_sources(self):
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "test.pt"
            report = {
                "checkpoint_sha256": "abc",
                "dataset_group_sha256": [hashlib.sha256(b"shared").hexdigest()],
            }
            model.with_suffix(".train.json").write_text(json.dumps(report))
            for clip in (
                {"id": "shared", "group": "x"},
                {"id": "a", "group": "shared"},
            ):
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    _check_training(model, "abc", [clip])


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch required")
class RefinerTests(unittest.TestCase):
    def setUp(self):
        import torch

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "fixture.pt"
        self.frames = np.random.default_rng(42).integers(
            48, 176, (5, 33, 47, 3), dtype=np.uint8
        )
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def backend(self, version=2, *, initial=False, tile=16):
        import torch

        from neural.refiner import DetailRefiner

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(55)
            model = DetailRefiner(version)
            if not initial:
                torch.nn.init.normal_(model.layers[-2].weight, std=0.07)
        torch.save(
            {
                "model_id": "refiner-x2",
                "version": version,
                "state_dict": model.state_dict(),
            },
            self.path,
        )
        receipt = {
            "checkpoint_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()
        }
        self.path.with_suffix(".train.json").write_text(json.dumps(receipt))
        return create_backend(
            "refiner-x2", self.path, tile=tile, allow_unvalidated=True
        )

    def test_zero_weights_are_identical_to_bicubic(self):
        for version in (1, 2):
            backend = self.backend(version, initial=True)
            actual = backend.enhance_window(self.frames[:3], 1)
            expected, _ = next(restore_stream(self.frames[1:2], method="bicubic"))
            np.testing.assert_array_equal(actual, expected)

    def test_texture_model_rounds_only_after_adding_the_correction(self):
        import cv2
        import torch

        model = self.backend(tile=0)
        base = cv2.resize(
            self.frames[1].astype(np.float32) / 255,
            (94, 66),
            interpolation=cv2.INTER_CUBIC,
        )
        base = np.clip(base, 0, 1) * 255
        delta = torch.full((1, 1, 66, 94), 0.4 / 255)
        with patch.object(model.model, "forward", return_value=delta):
            actual = model.enhance_window(self.frames[:3], 1)
        expected = np.clip(
            np.rint(base + float(delta[0, 0, 0, 0]) * 255), 0, 255
        ).astype(np.uint8)
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(np.any(actual != np.rint(base)))

    def test_odd_tile_and_boundaries(self):
        for version in (1, 2):
            frames = self.frames[1:4]
            full = self.backend(version, tile=0).enhance_window(frames, 1)
            tiled = self.backend(version, tile=13).enhance_window(frames, 1)
            np.testing.assert_allclose(full, tiled, atol=1, rtol=0)
            self.assertEqual(full.shape, (66, 94, 3))
            base, _ = next(restore_stream(frames[1:2], method="bicubic"))
            self.assertLessEqual(np.abs(full.astype(float) - base).max(), 26)
            self.assertTrue(np.any(full != base))

    def test_temporal_context_isolated_at_cut(self):
        backend = self.backend()
        results = list(
            restore_stream(
                self.frames,
                method="refiner-x2",
                enhancer=backend,
                context={"cuts": [2]},
            )
        )
        self.assertEqual(
            [x["source_frames"] for _, x in results],
            [[0, 1], [0, 1], [2, 3], [2, 3, 4], [3, 4]],
        )
        for i, frames, anchor in ((1, self.frames[:2], 1), (2, self.frames[2:4], 0)):
            np.testing.assert_array_equal(
                results[i][0], backend.enhance_window(frames, anchor)
            )

    def test_corruption_rejected_before_torch_load(self):
        self.backend()
        self.path.write_bytes(b"damaged")
        with (
            patch(
                "torch.load", side_effect=AssertionError("unexpected deserialization")
            ),
            self.assertRaisesRegex(ValueError, "SHA256"),
        ):
            create_backend("refiner-x2", self.path, allow_unvalidated=True)

    def test_texture_seed_and_lock_recovery(self):
        import random

        from cinemarestore.refiner_train import _add_texture, _exclusive_training

        source = self.frames[:4, :32, :32, 0].copy()
        a = _add_texture(source, random.Random(203))
        b = _add_texture(source, random.Random(203))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, source))
        with (
            _exclusive_training(self.path),
            self.assertRaisesRegex(RuntimeError, "reserve"),
            _exclusive_training(self.path),
        ):
            self.fail("duplicate training should fail")
        with _exclusive_training(self.path):
            self.assertFalse(self.path.exists())
