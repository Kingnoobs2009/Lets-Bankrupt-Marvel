"""Model safety/geometry contracts plus opt-in actual-checkpoint smoke tests."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from neural.model_registry import MODELS, ModelSpec, fetch_model, verify_weights
from neural.sr_backend import _tiled_enhance, create_backend


ROOT = Path(__file__).resolve().parents[1]
FSRCNN_WEIGHTS = ROOT / 'models/FSRCNN_x2.pb'
RRDB_WEIGHTS = ROOT / 'models/RealESRGAN_x2plus.pth'


class ModelBackendTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)

    def test_import_does_not_import_optional_torch_or_download(self):
        result = subprocess.run([sys.executable, '-c',
            'import sys; import neural.sr_backend; assert "torch" not in sys.modules'],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_tiling_preserves_every_pixel_and_phase_for_odd_sizes(self):
        rng = np.random.default_rng(814)
        rgb = rng.integers(0, 256, (39, 57, 3), dtype=np.uint8)
        original = rgb.copy()
        shapes = []
        def fake_network(image):
            self.assertEqual(image.shape[0] % 2, 0)
            self.assertEqual(image.shape[1] % 2, 0)
            shapes.append(image.shape)
            return image.repeat(2, 0).repeat(2, 1)
        output = _tiled_enhance(rgb, fake_network, tile=13, halo=7, alignment=2)
        np.testing.assert_array_equal(output, rgb.repeat(2, 0).repeat(2, 1))
        np.testing.assert_array_equal(rgb, original)
        self.assertGreater(len(shapes), 1)
        self.assertTrue(all(max(s[:2]) <= 13 + 14 + 4 for s in shapes))

    def test_tiling_preserves_pixel_unshuffle_phase_with_odd_tile_stride(self):
        rgb = np.random.default_rng(59).integers(0, 256, (39, 57, 3), dtype=np.uint8)
        # A phase-sensitive network retains only the top-left sample of each
        # 2x2 cell. An odd extended tile origin would visibly shift this lattice.
        def phase_sensitive(image):
            return image[::2, ::2].repeat(4, 0).repeat(4, 1)
        whole = _tiled_enhance(rgb, phase_sensitive, tile=0, halo=0, alignment=2)
        tiled = _tiled_enhance(rgb, phase_sensitive, tile=13, halo=7, alignment=2)
        np.testing.assert_array_equal(tiled, whole)

    def test_bad_pixels_and_bad_network_geometry_fail(self):
        for data in (np.zeros((2, 2), np.uint8), np.zeros((0, 2, 3), np.uint8),
                     np.zeros((2, 2, 3), np.float32), np.zeros((2, 2, 4), np.uint8)):
            with self.assertRaises(ValueError):
                _tiled_enhance(data, lambda x: x, tile=8, halo=8)
        rgb = np.zeros((2, 3, 3), np.uint8)
        for network in (lambda x: x, lambda x: np.zeros((4, 6, 3), np.float32)):
            with self.assertRaises(ValueError):
                _tiled_enhance(rgb, network, tile=8, halo=8)

    def test_unverified_checkpoint_is_rejected_before_parser(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'unknown.pb'
            path.write_bytes(b'unknown')
            with self.assertRaisesRegex(ValueError, 'size mismatch'):
                create_backend('fsrcnn-x2', path)
            path.write_bytes(b'\0' * MODELS['fsrcnn-x2'].size_bytes)
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                create_backend('fsrcnn-x2', path)
        with self.assertRaises(ValueError):
            create_backend('unregistered-model', '/none')
        with self.assertRaisesRegex(ValueError, 'weights'):
            create_backend('fsrcnn-x2', None)

    def test_invalid_configuration_does_not_silently_change_device(self):
        for kwargs in ({'device': 'cuda'}, {'precision': 'fp16'}, {'tile': 7},
                       {'tile': True}, {'halo': 5}, {'halo': -1}):
            with self.assertRaises(ValueError):
                create_backend('fsrcnn-x2', '/none', **kwargs)
        for kwargs in ({'device': 'cuda:-1'}, {'precision': 'bf16'},
                       {'precision': 'fp16', 'device': 'cpu'}, {'halo': 7}):
            with self.assertRaises(ValueError):
                create_backend('realesrgan-x2plus', '/none', **kwargs)

    def test_explicit_download_checks_bytes_cleans_failure_and_preserves_existing(self):
        payload = b'controlled-checkpoint-fixture'
        spec = ModelSpec('fixture', 'fixture.pb', hashlib.sha256(payload).hexdigest(),
                         len(payload), 'https://example.invalid/fixture.pb', 'fixture', 'test only', 'fixture')
        class Response(io.BytesIO):
            def geturl(self):
                return spec.url
        with tempfile.TemporaryDirectory() as folder, patch('neural.model_registry.get_model_spec', return_value=spec):
            with patch('neural.model_registry.urlopen', return_value=Response(payload)):
                receipt = fetch_model('fixture', folder)
            target = Path(receipt['path'])
            self.assertEqual(target.read_bytes(), payload)
            self.assertFalse(receipt['already_present'])
            with patch('neural.model_registry.urlopen', side_effect=AssertionError('unexpected network')):
                self.assertTrue(fetch_model('fixture', folder)['already_present'])
            target.write_bytes(b'untouched bad file')
            with self.assertRaises(ValueError):
                fetch_model('fixture', folder)
            self.assertEqual(target.read_bytes(), b'untouched bad file')
            target.unlink()
            with patch('neural.model_registry.urlopen', return_value=Response(payload + b'overflow')):
                with self.assertRaisesRegex(ValueError, 'exceeds'):
                    fetch_model('fixture', folder)
            self.assertEqual(list(Path(folder).iterdir()), [])
            wrong = bytes([payload[0] ^ 1]) + payload[1:]
            with patch('neural.model_registry.urlopen', return_value=Response(wrong)):
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    fetch_model('fixture', folder)
            self.assertEqual(list(Path(folder).iterdir()), [])

    @unittest.skipUnless(FSRCNN_WEIGHTS.is_file(), 'download the pinned FSRCNN checkpoint for integration')
    def test_actual_fsrcnn_is_deterministic_and_has_no_tile_seams(self):
        rgb = np.random.default_rng(41).integers(20, 230, (45, 59, 3), dtype=np.uint8)
        before = rgb.copy()
        model = create_backend('fsrcnn-x2', FSRCNN_WEIGHTS, tile=0)
        whole = model.enhance(rgb)
        model.tile = 17
        tiled = model.enhance(rgb)
        self.assertEqual(tiled.shape, (90, 118, 3))
        self.assertLessEqual(int(np.max(np.abs(whole.astype(int) - tiled.astype(int)))), 1)
        np.testing.assert_array_equal(tiled, model.enhance(rgb))
        np.testing.assert_array_equal(rgb, before)
        model.reset()
        self.assertEqual(model.metadata()['sha256'], MODELS['fsrcnn-x2'].sha256)
        json.dumps(model.metadata(), allow_nan=False)

    @unittest.skipUnless(RRDB_WEIGHTS.is_file() and importlib.util.find_spec('torch'),
                         'optional torch and pinned RRDB checkpoint required')
    def test_actual_rrdb_checkpoint_runs_on_cpu_and_handles_odd_shape(self):
        import torch
        torch.set_num_threads(1)
        model = create_backend('realesrgan-x2plus', RRDB_WEIGHTS, tile=16)
        rgb = np.random.default_rng(17).integers(10, 230, (17, 21, 3), dtype=np.uint8)
        output = model.enhance(rgb)
        self.assertEqual(output.shape, (34, 42, 3))
        self.assertEqual(output.dtype, np.uint8)
        np.testing.assert_array_equal(output, model.enhance(rgb))
        self.assertFalse(model.model.training)
        self.assertFalse(any(p.requires_grad for p in model.model.parameters()))
        self.assertEqual(model.metadata()['device'], 'cpu')
        json.dumps(model.metadata(), allow_nan=False)
        class InvalidNetwork(torch.nn.Module):
            def forward(self, image):
                return image.repeat_interleave(2, 2).repeat_interleave(2, 3) * float('nan')
        model.model = InvalidNetwork()
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            model.enhance(rgb)
        if not torch.cuda.is_available():
            with self.assertRaisesRegex(RuntimeError, 'CUDA requested but unavailable'):
                create_backend('realesrgan-x2plus', RRDB_WEIGHTS, device='cuda')


if __name__ == '__main__':
    unittest.main()
