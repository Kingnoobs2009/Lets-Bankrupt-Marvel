"""Verified bounded-window BasicVSR inference; native 4x output reduced to 2x."""
import hashlib
import io
import re

import numpy as np

from neural.model_registry import verify_weights
from neural.sr_backend import _Backend


class BasicVSRBackend(_Backend):
    temporal = True
    temporal_model = True
    max_window = 5

    def __init__(self, weights_path, *, device='cpu', tile=128, halo=32, precision='fp32'):
        super().__init__('basicvsr-reds4-x2', device=device, tile=tile, halo=halo, precision=precision)
        if not isinstance(device, str) or re.fullmatch(r'cpu|cuda(?::[0-9]+)?', device) is None:
            raise ValueError('device must be cpu, cuda, or cuda:N')
        if precision != 'fp32':
            raise ValueError('BasicVSR currently supports explicit FP32 only')
        if tile and halo < 8:
            raise ValueError('BasicVSR tiled inference needs halo >= 8; default is 32')
        verify_weights(self.spec.model_id, weights_path)
        try:
            import torch
        except ImportError as error:
            raise RuntimeError('BasicVSR requires the optional PyTorch dependency') from error
        self.torch = torch
        self.torch_device = torch.device(device)
        if self.torch_device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA requested but unavailable; no implicit CPU fallback is applied')
            if self.torch_device.index is not None and self.torch_device.index >= torch.cuda.device_count():
                raise ValueError('CUDA device index is out of range')
        with open(weights_path, 'rb') as handle:
            content = handle.read()
        if hashlib.sha256(content).hexdigest() != self.spec.sha256:
            raise ValueError('checkpoint changed after verification')
        checkpoint = torch.load(io.BytesIO(content), map_location='cpu', weights_only=True)
        state = checkpoint.get('state_dict') if isinstance(checkpoint, dict) else None
        if not isinstance(state, dict) or not state or any(not key.startswith('generator.') for key in state):
            raise ValueError('expected the registered MMagic generator state dictionary')
        from neural.basicvsr_architecture import BasicVSRNet
        self.model = BasicVSRNet(mid_channels=64, num_blocks=30, spynet_pretrained=None)
        self.model.load_state_dict({key[len('generator.'):]: value for key, value in state.items()}, strict=True)
        self.model = self.model.eval().to(device=self.torch_device, dtype=torch.float32)
        self.model.requires_grad_(False)
        self.device = str(next(self.model.parameters()).device)

    def _enhance_patch(self, frames, anchor):
        torch = self.torch
        count, height, width, _ = frames.shape
        pad_h, pad_w = max(0, 64 - height), max(0, 64 - width)
        if pad_h or pad_w:
            frames = np.pad(frames, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        data = np.ascontiguousarray(frames.transpose(0, 3, 1, 2)[None], dtype=np.float32) / 255
        with torch.inference_mode():
            tensor = torch.from_numpy(data).to(self.torch_device)
            try:
                native = self.model(tensor)
            except torch.cuda.OutOfMemoryError as error:
                raise RuntimeError('BasicVSR CUDA out of memory; reduce --tile. No fallback was applied.') from error
            expected = (1, count, 3, data.shape[-2] * 4, data.shape[-1] * 4)
            if tuple(native.shape) != expected or not bool(torch.isfinite(native).all()):
                raise ValueError('BasicVSR returned invalid dimensions or nonfinite pixels')
            # Explicit native-4x -> output-2x area averaging, before quantization.
            output = torch.nn.functional.avg_pool2d(native[:, anchor], kernel_size=2, stride=2)
            rgb = output[0, :, :height * 2, :width * 2].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
        return np.rint(rgb * 255).astype(np.uint8)

    def enhance_window(self, frames, anchor_index):
        data = np.asarray(frames)
        if (data.ndim != 4 or data.dtype != np.uint8 or data.shape[-1] != 3
                or not 1 <= len(data) <= self.max_window or min(data.shape[1:3]) < 16):
            raise ValueError('BasicVSR expects 1..5 uint8 RGB frames of identical size, at least 16x16')
        if type(anchor_index) is not int or not 0 <= anchor_index < len(data):
            raise ValueError('invalid BasicVSR anchor index')
        _, height, width, _ = data.shape
        output = np.empty((height * 2, width * 2, 3), np.uint8)
        step = self.tile or max(height, width)
        for top in range(0, height, step):
            bottom = min(top + step, height)
            for left in range(0, width, step):
                right = min(left + step, width)
                y0, x0 = max(0, top - self.halo), max(0, left - self.halo)
                y1, x1 = min(height, bottom + self.halo), min(width, right + self.halo)
                block = self._enhance_patch(np.ascontiguousarray(data[:, y0:y1, x0:x1]), anchor_index)
                output[top * 2:bottom * 2, left * 2:right * 2] = block[
                    (top - y0) * 2:(bottom - y0) * 2, (left - x0) * 2:(right - x0) * 2]
        return output

    def enhance(self, rgb):
        return self.enhance_window(np.asarray(rgb)[None], 0)

    def metadata(self):
        result = {**super().metadata(), 'backend': 'PyTorch BasicVSR/SPyNet',
                  'torch_version': self.torch.__version__, 'temporal_model': True,
                  'max_window': self.max_window, 'native_scale': 4, 'output_scale': 2,
                  'scale_conversion': 'native 4x float output area-averaged to 2x before uint8 quantization',
                  'source_commit': '0a560bba9b79ebe78574e1d4cbbdd0e798e63568',
                  'source_sha256': 'fbe7f1c5add38df66458a54ed4d6f1da9ef623708705a97e026a72453f9ec8a0',
                  'checkpoint_prefix_removed': 'generator.',
                  'window_contract': 'caller must isolate shot; 1..5 frames; recurrent state resets on every window',
                  'spatial_padding': 'patches smaller than 64 pixels are reflection padded and cropped',
                  'tile_equivalence': 'approximate: tiled flow and propagation can differ from full-frame inference',
                  'single_frame_policy': 'zero-length flow sequence; no duplicated observations',
                  'limitations': ['pretrained on REDS BIx4, not trained for blind cinema restoration or native 2x',
                                  'bounded windows differ from full-shot recurrent inference',
                                  'no learned semantic scene conditioning or calibrated uncertainty']}
        if self.torch_device.type == 'cuda':
            result['cuda_device_name'] = self.torch.cuda.get_device_name(self.torch_device)
        return result
