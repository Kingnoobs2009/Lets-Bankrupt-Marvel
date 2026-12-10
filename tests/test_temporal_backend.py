"""Actual pinned BasicVSR checkpoint and temporal/window contracts."""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

from neural.sr_backend import create_backend

WEIGHTS = Path(__file__).resolve().parents[1] / 'models/basicvsr_reds4_20120409-0e599677.pth'


@unittest.skipUnless(WEIGHTS.is_file() and importlib.util.find_spec('torch'),
                     'optional torch and pinned BasicVSR checkpoint required')
class TemporalBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)
        cls.torch = torch
        cls.backend = create_backend('basicvsr-reds4-x2', WEIGHTS, tile=0)
        cls.frames = np.random.default_rng(2026).integers(20, 230, (3, 24, 31, 3), dtype=np.uint8)

    def test_actual_temporal_model_uses_neighbors_and_is_deterministic(self):
        original = self.frames.copy()
        output = self.backend.enhance_window(self.frames, 1)
        self.assertEqual(output.shape, (48, 62, 3))
        self.assertEqual(output.dtype, np.uint8)
        np.testing.assert_array_equal(output, self.backend.enhance_window(self.frames, 1))
        changed = self.frames.copy()
        changed[0] = 255 - changed[0]
        changed[2] = 0
        alternative = self.backend.enhance_window(changed, 1)
        self.assertGreater(float(np.abs(output.astype(float) - alternative.astype(float)).mean()), .01)
        np.testing.assert_array_equal(self.frames, original)
        self.assertFalse(self.backend.model.training)
        self.assertFalse(any(parameter.requires_grad for parameter in self.backend.model.parameters()))

    def test_single_frame_and_reset_have_no_restored_history(self):
        before = self.backend.enhance(self.frames[1])
        self.backend.enhance_window(self.frames, 1)
        self.backend.reset()
        np.testing.assert_array_equal(before, self.backend.enhance(self.frames[1]))
        metadata = self.backend.metadata()
        self.assertTrue(metadata['temporal_model'])
        self.assertEqual(metadata['max_window'], 5)
        self.assertEqual((metadata['native_scale'], metadata['output_scale']), (4, 2))
        json.dumps(metadata, allow_nan=False)

    def test_window_limit_anchor_precision_and_input_contracts(self):
        for frames, anchor in ((np.tile(self.frames, (2, 1, 1, 1)), 0), (self.frames, -1),
                               (self.frames, True), (self.frames, 3), (self.frames.astype(float), 1),
                               (self.frames[:, :8], 1)):
            with self.assertRaises(ValueError):
                self.backend.enhance_window(frames, anchor)
        with self.assertRaisesRegex(ValueError, 'FP32'):
            create_backend('basicvsr-reds4-x2', WEIGHTS, precision='fp16')
        if not self.torch.cuda.is_available():
            with self.assertRaisesRegex(RuntimeError, 'CUDA requested but unavailable'):
                create_backend('basicvsr-reds4-x2', WEIGHTS, device='cuda')

    def test_zero_flow_warp_is_identity(self):
        from neural.basicvsr_architecture import flow_warp
        image = self.torch.arange(48, dtype=self.torch.float32).reshape(1, 1, 6, 8)
        flow = self.torch.zeros((1, 6, 8, 2), dtype=self.torch.float32)
        self.torch.testing.assert_close(flow_warp(image, flow), image, atol=1e-5, rtol=0)


if __name__ == '__main__':
    unittest.main()
