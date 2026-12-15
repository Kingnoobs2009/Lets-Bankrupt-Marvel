"""CPU checks for contrast-gated inference with a real, local v2 network."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neural.sr_backend import create_backend
from neural.video_pipeline import restore_stream

METHOD = "refiner-detail-x2"


class DetailOptInTests(unittest.TestCase):
    def test_requires_explicit_opt_in_before_reading_weights(self):
        for value in (False, None, "true", 1):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "allow-unvalidated"),
            ):
                create_backend(METHOD, "missing.pt", allow_unvalidated=value)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch required")
class DetailInferenceTests(unittest.TestCase):
    def setUp(self):
        import torch

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.weights = Path(directory.name) / "fixture.pt"
        self.frames = np.random.default_rng(42).integers(
            48, 176, (5, 33, 47, 3), dtype=np.uint8
        )
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def checkpoint(self, *, version=2, zero=False, std=0.07):
        import torch

        from neural.refiner import DetailRefiner

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(55)
            model = DetailRefiner(version)
            if not zero:
                torch.nn.init.normal_(model.layers[-2].weight, std=std)
        torch.save(
            {
                "model_id": "refiner-x2",
                "version": version,
                "state_dict": model.state_dict(),
            },
            self.weights,
        )
        digest = hashlib.sha256(self.weights.read_bytes()).hexdigest()
        self.weights.with_suffix(".train.json").write_text(
            json.dumps({"checkpoint_sha256": digest})
        )

    def backend(self, tile=13):
        return create_backend(METHOD, self.weights, tile=tile, allow_unvalidated=True)

    def test_rejects_v1_checkpoint(self):
        self.checkpoint(version=1)
        with self.assertRaisesRegex(ValueError, "version 2"):
            self.backend()

    def test_neutral_corrections_preserve_bicubic(self):
        for zero, frames in (
            (True, self.frames[:3]),
            (False, np.full_like(self.frames[:3], 117)),
        ):
            with self.subTest(zero=zero):
                self.checkpoint(zero=zero)
                actual = self.backend().enhance_window(frames, 1)
                expected, _ = next(restore_stream(frames[1:2], method="bicubic"))
                np.testing.assert_array_equal(actual, expected)

    def test_flat_anchor_does_not_inherit_neighbor_texture(self):
        self.checkpoint(std=0.6)
        frames = self.frames[:3].copy()
        frames[1] = 117
        plain = create_backend(
            "refiner-x2", self.weights, tile=13, allow_unvalidated=True
        )
        self.assertTrue(np.any(plain.enhance_window(frames, 1) != 117))
        gated = self.backend().enhance_window(frames, 1)
        np.testing.assert_array_equal(gated, np.full_like(gated, 117))

    def test_odd_tiles_match_full_frame_and_limit_changes(self):
        self.checkpoint(std=2.0)
        frames = self.frames[1:4]
        whole = self.backend(tile=0)
        metadata = whole.metadata()
        self.assertEqual(metadata["model_id"], "refiner-x2")
        self.assertEqual(metadata["inference_method"], METHOD)
        full = whole.enhance_window(frames, 1)
        tiled = self.backend().enhance_window(frames, 1)
        np.testing.assert_allclose(full, tiled, atol=1, rtol=0)
        base, _ = next(restore_stream(frames[1:2], method="bicubic"))
        for output in (full, tiled):
            self.assertEqual(output.dtype, np.uint8)
            self.assertEqual(output.shape, (66, 94, 3))
            delta = np.abs(output.astype(np.int16) - base)
            self.assertGreater(delta.max(), 0)
            self.assertLessEqual(delta.max(), 26)

    def test_cuts_match_processing_each_shot_in_isolation(self):
        self.checkpoint()
        backend = self.backend()
        joined = list(
            restore_stream(
                self.frames, method=METHOD, enhancer=backend, context={"cuts": [2]}
            )
        )
        self.assertEqual(
            [record["source_frames"] for _, record in joined],
            [[0, 1], [0, 1], [2, 3], [2, 3, 4], [3, 4]],
        )
        for start, stop in ((0, 2), (2, 5)):
            shot = restore_stream(
                self.frames[start:stop], method=METHOD, enhancer=self.backend()
            )
            for (image, _), (expected, _) in zip(joined[start:stop], shot, strict=True):
                np.testing.assert_array_equal(image, expected)
